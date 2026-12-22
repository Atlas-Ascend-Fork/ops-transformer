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
 * \file quant_flash_attn_block_cube_hifp4_nd.h
 * \brief
 */
#ifndef QUANT_FLASH_ATTN_BLOCK_CUBE_HIFP4_ND_H_
#define QUANT_FLASH_ATTN_BLOCK_CUBE_HIFP4_ND_H_
#include "../../../common/op_kernel/offset_calculator.h"
#include "matmul_hif4.h"
#include "../../../common/op_kernel/FixpipeOut.h"
#include "memory_copy_arch92_quant_flash_attn.h"
#include "../../../common/op_kernel/memcopy/attn_copy_gm_to_l1.h"

#include "../../../common/op_kernel/arch35/infer_flash_attention_comm_arch35.h"
#include "../../../common/op_kernel/arch35/flash_attention_score_common_regbase_arch35.h"
#include "kernel_operator_list_tensor_intf.h"
using namespace AscendC;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;
using namespace fa_base_matmul;
using namespace fa_hif4_matmul;
using namespace AttentionCommon;

namespace BaseApi {

template <typename INPUT_T, typename T, LayOutTypeEnum layout = LayOutTypeEnum::None,
          S1TemplateType s1TemplateType = S1TemplateType::Aligned128,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128,
          DTemplateType dTemplateType = DTemplateType::Aligned128,
          DTemplateType dVTemplateType = DTemplateType::Aligned128, uint8_t KvLayoutType = 0, bool useDn = false>
class QuantFlashAttnBlockCubeHifp4Nd {
public:
    static constexpr uint32_t mBaseSize = (uint32_t)s1TemplateType;  // 64
    static constexpr uint32_t s2BaseSize = (uint32_t)s2TemplateType; // 1024
    static constexpr uint32_t dBaseSize = (uint32_t)dTemplateType;   // 128
    static constexpr uint32_t dVBaseSize = (uint32_t)dVTemplateType; // 128
    static constexpr uint32_t BASE_S2_C1_SIZE = 256U;
    static constexpr uint32_t BASE_K_BMM2 = 256U;
    static constexpr uint32_t MXFP_GROUP_SIZE = 32U;
    static constexpr uint32_t MXFP_MULTI_BASE_SIZE = 2U;
    static constexpr uint32_t HIF4_GROUP_SIZE = 64U;
    static constexpr uint32_t DB = 2U;
    static constexpr LayOutTypeEnum LAYOUT = layout;
    static constexpr bool PAGE_ATTENTION = (KvLayoutType > 0);
    static constexpr bool BMM2_TOUB = true;
    static constexpr bool USE_DN = useDn;
    static constexpr bool SPLITD = false;

    static constexpr FixpipeConfig BMM2_FIXPIPE_CONFIG = {CO2Layout::ROW_MAJOR, BMM2_TOUB};
    static constexpr FixpipeConfig PFA_CFG_COLUMN_MAJOR_UB = {
        CO2Layout::COLUMN_MAJOR,
        true}; // COLUMN_MAJOR: 使能NZ2DN，输出数据格式为ND格式; true: 用于用户指定目的地址的位置是否是UB
    static constexpr GmFormat Q_FORMAT = GetQueryGmFormat<layout>();
    static constexpr GmFormat KV_FORMAT = GetKVGmFormat<layout, KvLayoutType, PAGE_ATTENTION>();
    static constexpr GmFormat Q_SCALE_FORMAT = GmFormat::NTGD;
    static constexpr GmFormat K_SCALE_FORMAT = GetKeyScaleGmFormat<layout, KvLayoutType, PAGE_ATTENTION>();
    static constexpr GmFormat V_SCALE_FORMAT =
        (KvLayoutType == 3) ? GmFormat::PA_NZ_V_SCALE : GetValueScaleGmFormat<layout, KvLayoutType, PAGE_ATTENTION>();
    /* ============核内event id 分配============= */
    static constexpr int32_t EVENT_ID_Q_MTE1_MTE2_PING = 0;
    static constexpr int32_t EVENT_ID_Q_MTE1_MTE2_PONG = 1;
    static constexpr int32_t EVENT_ID_Q_MTE2_MTE1_PING = 0;
    static constexpr int32_t EVENT_ID_Q_MTE2_MTE1_PONG = 1;
    static constexpr int32_t EVENT_ID_INIT_MTE2_MTE1 = 7;

    static constexpr int32_t EVENT_ID_K_MTE1_MTE2_PING = 2;
    static constexpr int32_t EVENT_ID_K_MTE1_MTE2_PONG = 3;
    static constexpr int32_t EVENT_ID_K_MTE2_MTE1_PING = 2;
    static constexpr int32_t EVENT_ID_K_MTE2_MTE1_PONG = 3;

    static constexpr int32_t EVENT_ID_V_MTE1_MTE2_PING = 4;
    static constexpr int32_t EVENT_ID_V_MTE1_MTE2_PONG = 5;
    static constexpr int32_t EVENT_ID_V_MTE2_MTE1_PING = 4;
    static constexpr int32_t EVENT_ID_V_MTE2_MTE1_PONG = 5;

    static constexpr int32_t EVENT_ID_C1_M_MTE1_PING = 3;
    static constexpr int32_t EVENT_ID_C1_M_MTE1_PONG = 4;
    static constexpr int32_t EVENT_ID_C1_M_MTE1_Q = 7;

    static constexpr int32_t EVENT_ID_C1_MTE1_M_PING = 3;
    static constexpr int32_t EVENT_ID_C1_MTE1_M_PONG = 4;

    static constexpr int32_t EVENT_ID_C2_M_MTE1_PING = 5;
    static constexpr int32_t EVENT_ID_C2_M_MTE1_PONG = 6;
    static constexpr int32_t EVENT_ID_C2_MTE1_M_PING = 5;
    static constexpr int32_t EVENT_ID_C2_MTE_M1_PONG = 6;

    static constexpr int32_t EVENT_ID_C1_FIX_M_PING = 0;
    static constexpr int32_t EVENT_ID_C1_FIX_M_PONG = 1;
    static constexpr int32_t EVENT_ID_C1_M_FIX_PING = 0;
    static constexpr int32_t EVENT_ID_C1_M_FIX_PONG = 1;

    static constexpr int32_t EVENT_ID_C2_FIX_M = 2;
    static constexpr int32_t EVENT_ID_C2_M_FIX = 2;
    /* ============核间flag id 分配============= */
    static constexpr uint16_t FLAG_ID_V1_C1_BUFFER0 = 0;
    static constexpr uint16_t FLAG_ID_V1_C1_BUFFER1 = 1;
    static constexpr uint16_t FLAG_ID_V1_C1_BUFFER2 = 2;
    static constexpr uint16_t FLAG_ID_V1_C1_BUFFER3 = 3;
    static constexpr uint16_t FLAG_ID_C1_V1 = 4;

    static constexpr uint16_t FLAG_ID_C2_V1_PING = 5;
    static constexpr uint16_t FLAG_ID_C2_V1_PONG = 6;
    static constexpr uint16_t FLAG_ID_V1_C2_PING = 7;
    static constexpr uint16_t FLAG_ID_V1_C2_PONG = 8;

    static constexpr uint16_t FLAG_ID_V2_C2 = 9;
    static constexpr uint16_t FLAG_ID_C2_V2 = 10;
    // =================================L1 Buffer=================================
    static constexpr uint32_t BUFFER_CNT2 = 2;
    static constexpr uint32_t BUFFER_CNT4 = 4;
    static constexpr uint32_t BUFFER_CNT8 = 8;
    static constexpr uint32_t Q_L1_BYTE_SIZE =
        mBaseSize * dBaseSize / 2; // 2: sizeof hif4 is 0.5 Byte, 64*128/2 = 4*1024
    static constexpr uint32_t K_L1_BYTE_SIZE =
        BASE_S2_C1_SIZE * dBaseSize / 2; // 2: size of hif4 is 0.5 Byte, 256*128/2 = 16*1024
    static constexpr uint32_t V_L1_BYTE_SIZE =
        s2BaseSize * dBaseSize / 2; // 2: sizeof hif4 is 0.5 Byte, 1024*128/2 = 64*1024
    static constexpr uint32_t QSCALE_L1_BYTE_SIZE =
        mBaseSize * dBaseSize / HIF4_GROUP_SIZE * sizeof(float); // 64*128/64*4 = 0.5*1024
    static constexpr uint32_t KSCALE_L1_BYTE_SIZE =
        BASE_S2_C1_SIZE * dBaseSize / HIF4_GROUP_SIZE * sizeof(float); // 256*128/64*4 = 2*1024
    static constexpr uint32_t VSCALE_L1_BYTE_SIZE =
        s2BaseSize * dBaseSize / HIF4_GROUP_SIZE * sizeof(float);           // 1024*128/64*4 = 8*1024
    static constexpr uint32_t P_L1_BYTE_SIZE = mBaseSize * BASE_S2_C1_SIZE; // 64*256*1=16*1024
    static constexpr uint32_t PSCALE_L1_BYTE_SIZE =
        mBaseSize * BASE_S2_C1_SIZE / MXFP_GROUP_SIZE; // 64*256/32*1=0.5*1024

    // =================================L0 Buffer=================================
    static constexpr uint32_t Q_L0B_SIZE = mBaseSize * dBaseSize;       // 64 * 128 = 8k, Q为mm1右矩阵驻留L0B
    static constexpr uint32_t K_L0A_SIZE = BASE_S2_C1_SIZE * dBaseSize; // 256 * 128 = 32k, K为mm1左矩阵驻L0A双buffer
    static constexpr uint32_t P_L0A_SIZE = BASE_K_BMM2 * mBaseSize; // 256 * 64 = 16k, P为mm2左矩阵驻L0A双buffer
    static constexpr uint32_t V_L0B_SIZE =
        BASE_K_BMM2 * (dBaseSize + 16); // 256 * (128 + 16) = 36k, V为mm2右矩阵驻L0B双buffer(含rowsum N向分形)
    static constexpr uint32_t BMM1_L0C_SIZE = mBaseSize * BASE_S2_C1_SIZE;  // 64 * 256= 16k
    static constexpr uint32_t BMM2_L0C_SIZE = mBaseSize * (dBaseSize + 16); // 64 * (128 + 16)=9k

    using Q_T = INPUT_T;
    using KV_T = INPUT_T;
    using SCALE_T = hif4_scale;
    using MM_T = T;
    using mm2ResPos = typename std::conditional<BMM2_TOUB, Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>,
                                                Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_FORWARD>>::type;

    using MM1_DBUF_T = Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>;
    using MM2_ABUF_POLICY_T = BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD>;
    using MM2_ABUF_T = Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD>;
    using MM2_DBUF_T = mm2ResPos;

    /* ============确定key scale的类型============= */

    static constexpr bool IS_TND_LAYOUT =
        (LAYOUT == LayOutTypeEnum::LAYOUT_TND || LAYOUT == LayOutTypeEnum::LAYOUT_NTD);
    static constexpr bool Q_NEEDS_WZH = (GmLayoutParams<Q_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_TND);
    static constexpr bool KV_NEEDS_WZH = (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_TND);

    static constexpr ActualSeqLensMode Q_PARSER_MODE = GetQActSeqMode<LAYOUT>();
    static constexpr ActualSeqLensMode KV_PARSER_MODE = GetKvActSeqMode<LAYOUT, PAGE_ATTENTION>();

    using QSeqParserType = typename std::conditional<IS_TND_LAYOUT, ActualSeqLensParser<Q_PARSER_MODE, int32_t, true>,
                                                     ActualSeqLensParser<Q_PARSER_MODE, int32_t>>::type;

    using KvSeqParserType = typename std::conditional<(!PAGE_ATTENTION && IS_TND_LAYOUT),
                                                      ActualSeqLensParser<KV_PARSER_MODE, int32_t, true>,
                                                      ActualSeqLensParser<KV_PARSER_MODE, int32_t>>::type;

    using FaGmTensorQ = FaGmTensor<Q_T, Q_FORMAT, int32_t, Q_NEEDS_WZH>;
    using FaGmTensorKV = FaGmTensor<KV_T, KV_FORMAT, int32_t, KV_NEEDS_WZH>;
    using FaGmTensorQScale = FaGmTensor<SCALE_T, Q_SCALE_FORMAT, int32_t, Q_NEEDS_WZH>;
    using FaGmTensorKScale = FaGmTensor<SCALE_T, K_SCALE_FORMAT, int32_t, KV_NEEDS_WZH>;
    using FaGmTensorVScale = FaGmTensor<SCALE_T, V_SCALE_FORMAT, int32_t, KV_NEEDS_WZH>;

    /* ============确定key scale的类型============= */
    // hif4_nd: q为TND layout, kv为PA_NZ layout(KvLayoutType==3), GM上已是NZ排布, 无需DN2NZ/ND2NZ随路转换
    template <uint8_t kvLayoutType>
    struct KeyScaleGmToL1Sel {
        using Type = std::conditional_t<(kvLayoutType == 3), // 3: PA_NZ
                                        CopyKeyScaleGmToL1<SCALE_T, K_SCALE_FORMAT, L1Format::NZ, ScaleTrans::NO_TRANS>,
                                        CopyKeyScaleGmToL1<SCALE_T, K_SCALE_FORMAT, L1Format::NZ, ScaleTrans::DN2NZ>>;
    };

    /* ============确定value scale的类型============= */
    template <uint8_t kvLayoutType>
    struct ValueScaleGmToL1Sel {
        using Type =
            std::conditional_t<(kvLayoutType == 3), // 3: PA_NZ
                               CopyValueScaleGmToL1<SCALE_T, V_SCALE_FORMAT, L1Format::NZ, ScaleTrans::NO_TRANS>,
                               CopyValueScaleGmToL1<SCALE_T, V_SCALE_FORMAT, L1Format::NZ, ScaleTrans::ND2NZ>>;
    };

    using KeyScaleGmToL1Type = typename KeyScaleGmToL1Sel<KvLayoutType>::Type;
    using ValueScaleGmToL1Type = typename ValueScaleGmToL1Sel<KvLayoutType>::Type;

    using ConstInfoX = ConstInfo_t;
    /* =====================GM变量(with layout)==================== */
    FaGmTensorQ queryGm;
    FaGmTensorKV keyGm;
    FaGmTensorKV valueGm;
    FaGmTensorQScale queryScaleGm;
    FaGmTensorKScale keyScaleGm;
    FaGmTensorVScale valueScaleGm;
    GlobalTensor<int32_t> blockTableGm;

    QSeqParserType* qSeqParserPtr = nullptr;
    KvSeqParserType* kvSeqParserPtr = nullptr;

    /* q为TND layout(Q_FORMAT=TNGD), CopyQueryGmToL1的TNGD路径走GS1_MERGE分支, 坐标用GmCoordGs1Merge */
    CopyQueryGmToL1<Q_T, Q_FORMAT, L1Format::NZ, InnerMLayout::GS1_MERGE_LAYOUT> copyQueryGmToL1;
    CopyKvGmToL1<KV_T, KV_FORMAT> copyKvGmToL1;
    CopyQueryScaleGmToL1<SCALE_T, Q_SCALE_FORMAT> copyQueryScaleGmToL1;
    KeyScaleGmToL1Type copyKeyScaleGmToL1;
    ValueScaleGmToL1Type copyValueScaleGmToL1;

    /* =====================静态LocalTensor成员====================*/
    // L1 静态Tensor (替代原bank0Buffer/bank1Buffer的GetWithOffset切片)
    // L1布局: bank0 256K + bank1 256K, 与vec侧共享物理L1地址
    LocalTensor<uint8_t> KTensor[BUFFER_CNT8]; // bank less conflict
    LocalTensor<uint8_t> VTensor[BUFFER_CNT2];
    LocalTensor<uint8_t> QTensor[BUFFER_CNT2];
    LocalTensor<uint8_t> QscaleTensor[BUFFER_CNT2];
    LocalTensor<uint8_t> KscaleTensor[BUFFER_CNT8];
    LocalTensor<uint8_t> VscaleTensor[BUFFER_CNT2];
    LocalTensor<uint16_t> RowSumFullOneVandScale;
    LocalTensor<uint8_t> PTensor[BUFFER_CNT8];      // P矩阵, 与vec侧共享L1
    LocalTensor<uint8_t> PscaleTensor[BUFFER_CNT2]; // Pscale, 与vec侧共享L1

    // L0 静态Tensor (替代原TPipe->InitBuffer + TBuf->Get)
    // mm1: K左矩阵驻L0A双buffer, Q右矩阵驻留L0B;
    // mm2: P左矩阵驻L0A双buffer, V右矩阵驻L0B双buffer(rowsum全1矩阵预载于V的N向分形)
    LocalTensor<INPUT_T> mmKL0ATensors[BUFFER_CNT2];
    LocalTensor<INPUT_T> mmQL0BTensor;
    LocalTensor<uint8_t> mmPL0ATensors[BUFFER_CNT2];
    LocalTensor<INPUT_T> mmVL0BTensors[BUFFER_CNT2];
    LocalTensor<float> mm1L0CTensors[BUFFER_CNT2];
    LocalTensor<float> mm2L0CTensor;

    // UB 静态Tensor (cube侧fixpipe输出, 与vec侧共享物理UB地址)
    LocalTensor<half> mm1ResUBs[BUFFER_CNT4]; // bmm1结果(fixpipe写, vec读)
    LocalTensor<float> mm2ResUB;              // bmm2结果(fixpipe写, vec读)
    LocalTensor<float> rowSumNewUB;           // rowSumNew(fixpipe写, vec读)

    __gm__ uint8_t* keyPtr = nullptr;
    __gm__ uint8_t* valuePtr = nullptr;

    const ConstInfoX& constInfo;

    /*============================================================================== */
    __aicore__ inline QuantFlashAttnBlockCubeHifp4Nd(ConstInfoX& constInfo)
        : constInfo(constInfo){};

    __aicore__ inline void InitInput(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                     __gm__ uint8_t* blockTable, __gm__ uint8_t* dequantScaleQuery,
                                     __gm__ uint8_t* dequantScaleKey, __gm__ uint8_t* dequantScaleValue,
                                     QSeqParserType& qParser, KvSeqParserType& kvParser)
    {
        this->qSeqParserPtr = &qParser;
        this->kvSeqParserPtr = &kvParser;
        InitCubeInput(query, key, value, blockTable, dequantScaleQuery, dequantScaleKey, dequantScaleValue);
    }

    __aicore__ inline void InitTensors()
    {
        AllocEventID();
        static constexpr uint32_t BUFFER_NUM0 = 0;
        static constexpr uint32_t BUFFER_NUM1 = 1;
        static constexpr uint32_t BUFFER_NUM2 = 2;
        static constexpr uint32_t BUFFER_NUM3 = 3;
        static constexpr uint32_t BUFFER_NUM4 = 4;
        static constexpr uint32_t BUFFER_NUM5 = 5;
        static constexpr uint32_t BUFFER_NUM6 = 6;
        static constexpr uint32_t BUFFER_NUM7 = 7;
        static constexpr uint32_t KB_UNIT = 1024U;
        // L1 静态分配 - bank0: 256K, bank1: 256K
        // bank0 布局:
        //   KTensor[0-3]:   0~64K      (subLoop读槽间隔8K, K窗口由subLoop=0整块拷入)
        //   VTensor[0]:     64K~128K    (64K)
        //   KscaleTensor[0-3]: 128K~136K (2K * 4)
        //   VscaleTensor[0]:136K~144K  (8K)
        //   QTensor[0]:     144K~148K  (4K)
        //   QscaleTensor[0]:148K~148.5K  (0.5K)
        //   PTensor[0-3]:   149K~213K  (16K * 4)
        //   PscaleTensor[0]:213K~215K (2K)
        //   RowSumFullOneVandScale: 215K~217.25K (2.25K)
        // bank1 布局(对称):
        //   KTensor[4-7]:   0~64K      (subLoop读槽间隔8K, K窗口由subLoop=0整块拷入)
        //   VTensor[1]:     64K~128K    (64K)
        //   KscaleTensor[4-7]: 128K~136K (2K * 4)
        //   VscaleTensor[1]:136K~144K  (8K)
        //   QTensor[1]:     144K~148K  (4K)
        //   QscaleTensor[1]:148K~148.5K  (0.5K)
        //   PTensor[4-7]:   149K~213K  (16K * 4)
        //   PscaleTensor[1]:213K~215K (2K)
        // 使用 LocalTensor(TPosition, addr, size) 静态分配
        // bank0
        KTensor[BUFFER_NUM0] = LocalTensor<uint8_t>(TPosition::A1, 0 * KB_UNIT, K_L1_BYTE_SIZE);  // K_L1_BYTE_SIZE:16k
        KTensor[BUFFER_NUM1] = LocalTensor<uint8_t>(TPosition::A1, 8 * KB_UNIT, K_L1_BYTE_SIZE);  // 8: buffer address
        KTensor[BUFFER_NUM2] = LocalTensor<uint8_t>(TPosition::A1, 16 * KB_UNIT, K_L1_BYTE_SIZE); // 16: buffer address
        KTensor[BUFFER_NUM3] = LocalTensor<uint8_t>(TPosition::A1, 24 * KB_UNIT, K_L1_BYTE_SIZE); // 24: buffer address
        VTensor[BUFFER_NUM0] =
            LocalTensor<uint8_t>(TPosition::A1, 64 * KB_UNIT, V_L1_BYTE_SIZE); // 64: buffer address, V_L1_BYTE_SIZE:64k
        KscaleTensor[BUFFER_NUM0] = LocalTensor<uint8_t>(
            TPosition::A1, 128 * KB_UNIT, KSCALE_L1_BYTE_SIZE); // 128: buffer address, KSCALE_L1_BYTE_SIZE:2k
        KscaleTensor[BUFFER_NUM1] =
            LocalTensor<uint8_t>(TPosition::A1, 130 * KB_UNIT, KSCALE_L1_BYTE_SIZE); // 130: buffer address
        KscaleTensor[BUFFER_NUM2] =
            LocalTensor<uint8_t>(TPosition::A1, 132 * KB_UNIT, KSCALE_L1_BYTE_SIZE); // 132: buffer address
        KscaleTensor[BUFFER_NUM3] =
            LocalTensor<uint8_t>(TPosition::A1, 134 * KB_UNIT, KSCALE_L1_BYTE_SIZE); // 134: buffer address
        VscaleTensor[BUFFER_NUM0] = LocalTensor<uint8_t>(
            TPosition::A1, 136 * KB_UNIT, VSCALE_L1_BYTE_SIZE); // 136: buffer address, VSCALE_L1_BYTE_SIZE:8k
        QTensor[BUFFER_NUM0] = LocalTensor<uint8_t>(TPosition::A1, 144 * KB_UNIT,
                                                    Q_L1_BYTE_SIZE); // 144: buffer address, Q_L1_BYTE_SIZE:4k
        QscaleTensor[BUFFER_NUM0] = LocalTensor<uint8_t>(
            TPosition::A1, 148 * KB_UNIT, QSCALE_L1_BYTE_SIZE); // 148: buffer address, QSCALE_L1_BYTE_SIZE:0.5k
        PTensor[BUFFER_NUM0] = LocalTensor<uint8_t>(TPosition::A1, 149 * KB_UNIT,
                                                    P_L1_BYTE_SIZE); // 149: buffer address, P_L1_BYTE_SIZE:16k
        PTensor[BUFFER_NUM1] =
            LocalTensor<uint8_t>(TPosition::A1, 165 * KB_UNIT, P_L1_BYTE_SIZE); // 165: buffer address
        PTensor[BUFFER_NUM2] =
            LocalTensor<uint8_t>(TPosition::A1, 181 * KB_UNIT, P_L1_BYTE_SIZE); // 181: buffer address
        PTensor[BUFFER_NUM3] =
            LocalTensor<uint8_t>(TPosition::A1, 197 * KB_UNIT, P_L1_BYTE_SIZE); // 197: buffer address
        PscaleTensor[BUFFER_NUM0] =
            LocalTensor<uint8_t>(TPosition::A1, 213 * KB_UNIT,
                                 PSCALE_L1_BYTE_SIZE * BUFFER_CNT4); // 213: buffer address, PSCALE_L1_BYTE_SIZE:512
        static constexpr uint32_t RowSumFullOneVandScaleSize = 16 * 256 / 2 + 16 * 256 / 64 * sizeof(float);
        RowSumFullOneVandScale =
            LocalTensor<uint16_t>(TPosition::A1, 215 * KB_UNIT, RowSumFullOneVandScaleSize); // 215: buffer address
        // bank1 (偏移256K,即bank1起始)
        constexpr uint32_t BANK1_OFFSET = 256 * KB_UNIT;
        KTensor[BUFFER_NUM4] =
            LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 0 * KB_UNIT, K_L1_BYTE_SIZE); // K_L1_BYTE_SIZE:16k
        KTensor[BUFFER_NUM5] =
            LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 8 * KB_UNIT, K_L1_BYTE_SIZE); // 8: buffer address
        KTensor[BUFFER_NUM6] =
            LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 16 * KB_UNIT, K_L1_BYTE_SIZE); // 16: buffer address
        KTensor[BUFFER_NUM7] =
            LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 24 * KB_UNIT, K_L1_BYTE_SIZE); // 24: buffer address
        VTensor[BUFFER_NUM1] = LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 64 * KB_UNIT,
                                                    V_L1_BYTE_SIZE); // 64: buffer address, V_L1_BYTE_SIZE:64k
        KscaleTensor[BUFFER_NUM4] =
            LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 128 * KB_UNIT,
                                 KSCALE_L1_BYTE_SIZE); // 128: buffer address, KSCALE_L1_BYTE_SIZE:2k
        KscaleTensor[BUFFER_NUM5] = LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 130 * KB_UNIT,
                                                         KSCALE_L1_BYTE_SIZE); // 130: buffer address
        KscaleTensor[BUFFER_NUM6] = LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 132 * KB_UNIT,
                                                         KSCALE_L1_BYTE_SIZE); // 132: buffer address
        KscaleTensor[BUFFER_NUM7] = LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 134 * KB_UNIT,
                                                         KSCALE_L1_BYTE_SIZE); // 134: buffer address
        VscaleTensor[BUFFER_NUM1] =
            LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 136 * KB_UNIT,
                                 VSCALE_L1_BYTE_SIZE); // 136: buffer address, VSCALE_L1_BYTE_SIZE:8k
        QTensor[BUFFER_NUM1] = LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 144 * KB_UNIT,
                                                    Q_L1_BYTE_SIZE); // 144: buffer address, Q_L1_BYTE_SIZE:4k
        QscaleTensor[BUFFER_NUM1] =
            LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 148 * KB_UNIT,
                                 QSCALE_L1_BYTE_SIZE); // 148: buffer address, QSCALE_L1_BYTE_SIZE:0.5k
        PTensor[BUFFER_NUM4] = LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 149 * KB_UNIT,
                                                    P_L1_BYTE_SIZE); // 149: buffer address, P_L1_BYTE_SIZE:16k
        PTensor[BUFFER_NUM5] =
            LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 165 * KB_UNIT, P_L1_BYTE_SIZE); // 165: buffer address
        PTensor[BUFFER_NUM6] =
            LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 181 * KB_UNIT, P_L1_BYTE_SIZE); // 181: buffer address
        PTensor[BUFFER_NUM7] =
            LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 197 * KB_UNIT, P_L1_BYTE_SIZE); // 197: buffer address
        PscaleTensor[BUFFER_NUM1] =
            LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 213 * KB_UNIT,
                                 PSCALE_L1_BYTE_SIZE * BUFFER_CNT4); // 213: buffer address, PSCALE_L1_BYTE_SIZE:512

        // L0 静态分配
        // L0A(64K): K (16K * 2), P (16K * 2)
        // K为mm1左矩阵(S2, hif4), P为mm2左矩阵(S1, mxfp8); K与P分处不相交区域, 无需分时复用
        mmKL0ATensors[BUFFER_NUM0] = LocalTensor<INPUT_T>(TPosition::A2, 0, K_L0A_SIZE); // K_L0A_SIZE:32k
        mmKL0ATensors[BUFFER_NUM1] =
            LocalTensor<INPUT_T>(TPosition::A2, K_L0A_SIZE / 2, K_L0A_SIZE); // 2: sizeof hif4 is 0.5 Byte
        mmPL0ATensors[BUFFER_NUM0] = LocalTensor<uint8_t>(TPosition::A2, K_L0A_SIZE, P_L0A_SIZE); // 32: buffer address
        mmPL0ATensors[BUFFER_NUM1] =
            LocalTensor<uint8_t>(TPosition::A2, K_L0A_SIZE + P_L0A_SIZE, P_L0A_SIZE); // 48: buffer address
        // L0B(64K): Q (4K, mm1右矩阵驻留), V (18K * 2, mm2右矩阵, N向第9分形预载rowsum全1矩阵)
        // 注意: L0A与L0B物理独立,地址从0开始
        mmQL0BTensor = LocalTensor<INPUT_T>(TPosition::B2, 0, Q_L0B_SIZE); // Q_L0B_SIZE:8k
        mmVL0BTensors[BUFFER_NUM0] = LocalTensor<INPUT_T>(TPosition::B2, Q_L0B_SIZE / 2,
                                                          V_L0B_SIZE); // 2: sizeof hif4 is 0.5 Byte, V_L0B_SIZE:36k
        mmVL0BTensors[BUFFER_NUM1] = LocalTensor<INPUT_T>(TPosition::B2, (Q_L0B_SIZE + V_L0B_SIZE) / 2,
                                                          V_L0B_SIZE); // 2: sizeof hif4 is 0.5 Byte
        // L0C: mm1 (64K * 2), mm2 (36K)
        mm1L0CTensors[BUFFER_NUM0] = LocalTensor<float>(TPosition::CO1, 0, BMM1_L0C_SIZE); // BMM1_L0C_SIZE:16k
        mm1L0CTensors[BUFFER_NUM1] = LocalTensor<float>(TPosition::CO1, BMM1_L0C_SIZE * sizeof(float), BMM1_L0C_SIZE);
        mm2L0CTensor = LocalTensor<float>(TPosition::CO1, BMM1_L0C_SIZE * 2 * sizeof(float),
                                          BMM2_L0C_SIZE); // BMM2_L0C_SIZE:9k

        // UB 静态分配 (cube侧fixpipe输出, 与vec侧共享物理UB地址)
        // UB布局与原kernel InitMMResBuf一致:
        //   mm1Res: 0~128K (64*256 * 4个buffer, half类型)
        //   mm2Res: 192K~224K (64*128, float类型, 与 vec V2Res 224K 起相邻)
        //   rowSumOld: 269K (64, float, vec 侧)
        //   rowSumNew: 270K (64*8, float)
        mm1ResUBs[BUFFER_NUM0] = LocalTensor<half>(TPosition::VECCALC, 0, mBaseSize * BASE_S2_C1_SIZE);
        mm1ResUBs[BUFFER_NUM1] = LocalTensor<half>(TPosition::VECCALC, 512, mBaseSize * BASE_S2_C1_SIZE);
        mm1ResUBs[BUFFER_NUM2] = LocalTensor<half>(TPosition::VECCALC, 64 * KB_UNIT, mBaseSize * BASE_S2_C1_SIZE);
        mm1ResUBs[BUFFER_NUM3] = LocalTensor<half>(TPosition::VECCALC, 64 * KB_UNIT + 512, mBaseSize * BASE_S2_C1_SIZE);
        mm2ResUB = LocalTensor<float>(TPosition::VECCALC, 192 * KB_UNIT, mBaseSize * dBaseSize); // 192: buffer address
        static constexpr uint32_t FIX_NSIZE = 8; // 8: fixpipe使能channelSplit功能，nSize必须为8的倍数
        rowSumNewUB =
            LocalTensor<float>(TPosition::VECCALC, 270 * KB_UNIT, mBaseSize * FIX_NSIZE); // 270: buffer address
    }

    __aicore__ inline void ReleaseTensors()
    {
        FreeEventID();
    }

    __aicore__ inline void InitConstTensor()
    {
        // AMLA code
        static constexpr uint32_t constOffset =
            (16 * BASE_K_BMM2 / 2) /
            2; // 16行为单位添加, splitS2 = 256, sizeof(hif4)=0.5B, 2因为AMLAFullOneVandScale为uint16，每次偏移2B
        InitConstValueParams<uint16_t> initConstParam;
        // V
        initConstParam.repeatTimes = 1;
        initConstParam.blockNum =
            16 * BASE_K_BMM2 / 2 / 32; // NZ行方向最小分形16行，c2处s2切256，hif4数据类型，每个数据块32B 16*256*0.5/32
        initConstParam.dstGap = 0;
        initConstParam.initValue = (uint16_t)0x4444;            // 0x4444: 1 for hif4
        InitConstValue(RowSumFullOneVandScale, initConstParam); // 在mte2上

        // Vscale
        initConstParam.repeatTimes = BASE_K_BMM2 / 64; // 64: 32B of hif4
        initConstParam.blockNum = 1;
        initConstParam.dstGap = 1;
        initConstParam.initValue = (uint16_t)0x00c0; // 0x00c0: 1 for e6m2+e1_8
        InitConstValue(RowSumFullOneVandScale[constOffset], initConstParam);
        initConstParam.repeatTimes = BASE_K_BMM2 / 64; // 64: 32B of hif4
        initConstParam.blockNum = 1;
        initConstParam.dstGap = 1;
        initConstParam.initValue = (uint16_t)0x0000;                              // 0x0000: 0 for e1_16
        InitConstValue(RowSumFullOneVandScale[constOffset + 16], initConstParam); // 跨过第一个分形，16个2B

        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID_INIT_MTE2_MTE1);  // MTE2结束
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID_INIT_MTE2_MTE1); // MTE1开始

        // 搬运rowsum计算所需的矩阵(V为mm2右矩阵, 全1矩阵预载于V的L0B槽N向第9分形)
        LocalTensor<INPUT_T> VTensorTmp = RowSumFullOneVandScale.template ReinterpretCast<INPUT_T>();
        LocalTensor<uint16_t> VscaleTensorTmp = RowSumFullOneVandScale[constOffset];

        LocalTensor<INPUT_T> tempmmVL0ATensorPing = mmVL0BTensors[0][dBaseSize * 64]; // 64: 32B of hif4
        LocalTensor<INPUT_T> tempmmVL0AScaleTensorPing = mmVL0BTensors[0][dBaseSize * BASE_K_BMM2];
        LoadDataRowsumToL0A<INPUT_T, uint16_t>(tempmmVL0ATensorPing, VTensorTmp, VscaleTensorTmp, BASE_K_BMM2,
                                               dBaseSize); // C2在S2方向切256
        LoadDataRowsumMxToL0A<INPUT_T, uint16_t>(tempmmVL0AScaleTensorPing, VTensorTmp, VscaleTensorTmp, BASE_K_BMM2);
        LocalTensor<INPUT_T> tempmmVL0ATensorPong = mmVL0BTensors[1][dBaseSize * 64]; // 64: 32B of hif4
        LocalTensor<INPUT_T> tempmmVL0AScaleTensorPong = mmVL0BTensors[1][dBaseSize * BASE_K_BMM2];
        LoadDataRowsumToL0A<INPUT_T, uint16_t>(tempmmVL0ATensorPong, VTensorTmp, VscaleTensorTmp, BASE_K_BMM2,
                                               dBaseSize);
        LoadDataRowsumMxToL0A<INPUT_T, uint16_t>(tempmmVL0AScaleTensorPong, VTensorTmp, VscaleTensorTmp, BASE_K_BMM2);
    }

    __aicore__ inline void InitCubeInput(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                         __gm__ uint8_t* blockTable, __gm__ uint8_t* dequantScaleQuery,
                                         __gm__ uint8_t* dequantScaleKey, __gm__ uint8_t* dequantScaleValue)
    {
        if constexpr (PAGE_ATTENTION) {
            blockTableGm.SetGlobalBuffer((__gm__ int32_t*)blockTable);
        }

        InitQBuffer(constInfo.bSize, constInfo.realN2Size, constInfo.realGSize, constInfo.s1Size, constInfo.dSize,
                    queryGm, query);

        InitQScaleBuffer(constInfo.bSize, constInfo.realN2Size, constInfo.realGSize, constInfo.s1Size,
                         dBaseSize / HIF4_GROUP_SIZE, queryScaleGm, dequantScaleQuery);

        keyPtr = key;
        valuePtr = value;
        InitKVBuffer(constInfo.bSize, constInfo.s2Size, constInfo.n2Size, constInfo.blockSize, constInfo.dSize, keyGm,
                     key, constInfo.keyStrides.bnStride, constInfo.keyStrides.n2Stride);
        InitKVBuffer(constInfo.bSize, constInfo.s2Size, constInfo.n2Size, constInfo.blockSize, constInfo.dSizeV,
                     valueGm, value, constInfo.valueStrides.bnStride, constInfo.valueStrides.n2Stride);
        InitKScaleBuffer(constInfo.bSize, constInfo.s2Size, constInfo.n2Size, constInfo.blockSize,
                         dBaseSize / HIF4_GROUP_SIZE, keyScaleGm, dequantScaleKey);
        InitVScaleBuffer(constInfo.bSize, constInfo.s2Size / HIF4_GROUP_SIZE, constInfo.n2Size,
                         constInfo.blockSize / HIF4_GROUP_SIZE, constInfo.dSizeV, valueScaleGm, dequantScaleValue);
    }

    __aicore__ inline void InitQBuffer(uint32_t batchSize, uint32_t n2Size, uint32_t gSize, uint32_t qSeqSize,
                                       uint32_t headDim, FaGmTensorQ& qGmTensor, __gm__ uint8_t* gm)
    {
        qGmTensor.gmTensor.SetGlobalBuffer((__gm__ Q_T*)gm);
        if constexpr (Q_NEEDS_WZH) {
            qGmTensor.offsetCalculator.Init(n2Size, gSize, headDim, *this->qSeqParserPtr);
        } else {
            qGmTensor.offsetCalculator.Init(batchSize, n2Size, gSize, qSeqSize, headDim, *this->qSeqParserPtr);
        }
    }

    __aicore__ inline void InitQScaleBuffer(uint32_t batchSize, uint32_t n2Size, uint32_t gSize, uint32_t qSeqSize,
                                            uint32_t headDim, FaGmTensorQScale& qScaleGmTensor, __gm__ uint8_t* gm)
    {
        qScaleGmTensor.gmTensor.SetGlobalBuffer((__gm__ SCALE_T*)gm);
        if constexpr (Q_NEEDS_WZH) {
            qScaleGmTensor.offsetCalculator.Init(n2Size, gSize, headDim, *this->qSeqParserPtr);
        } else {
            qScaleGmTensor.offsetCalculator.Init(batchSize, n2Size, gSize, qSeqSize, headDim, *this->qSeqParserPtr);
        }
    }

    __aicore__ inline void InitKVBuffer(uint32_t batchSize, uint32_t kvSeqSize, uint32_t n2Size,
                                        uint32_t kvCacheBlockSize, uint32_t headDim, FaGmTensorKV& kvGmTensor,
                                        __gm__ uint8_t* gm, uint64_t bnStride, uint64_t n2Stride)
    {
        kvGmTensor.gmTensor.SetGlobalBuffer((__gm__ KV_T*)gm);
        if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_BNBD) {
            kvGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, headDim, blockTableGm,
                                             constInfo.maxBlockNumPerBatch, bnStride, n2Stride);
        } else if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_NZ) {
            uint32_t d0 = 64;
            uint32_t d1 = headDim / d0;
            kvGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, d1, d0, blockTableGm,
                                             constInfo.maxBlockNumPerBatch, bnStride, n2Stride);
        } else if constexpr (KV_NEEDS_WZH) {
            kvGmTensor.offsetCalculator.Init(n2Size, headDim, *this->kvSeqParserPtr);
        } else {
            kvGmTensor.offsetCalculator.Init(batchSize, n2Size, kvSeqSize, headDim);
            kvGmTensor.offsetCalculator.Init(*this->kvSeqParserPtr);
        }
    }

    __aicore__ inline void InitKScaleBuffer(uint32_t batchSize, uint32_t kvSeqSize, uint32_t n2Size,
                                            uint32_t kvCacheBlockSize, uint32_t headDim,
                                            FaGmTensorKScale& kScaleGmTensor, __gm__ uint8_t* gm)
    {
        kScaleGmTensor.gmTensor.SetGlobalBuffer((__gm__ SCALE_T*)gm);
        if constexpr (GmLayoutParams<K_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_BNBD) {
            kScaleGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, headDim, blockTableGm,
                                                 constInfo.maxBlockNumPerBatch, constInfo.kDescaleStrides.bnStride,
                                                 constInfo.kDescaleStrides.n2Stride);
        } else if constexpr (GmLayoutParams<K_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_K_SCALE_PA_NZ) {
            uint32_t bs0 = 16;
            uint32_t kvCacheBlockSize1 = kvCacheBlockSize / bs0;
            kScaleGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize1, headDim, bs0, blockTableGm,
                                                 constInfo.maxBlockNumPerBatch, constInfo.kDescaleStrides.bnStride,
                                                 constInfo.kDescaleStrides.n2Stride);
        } else if constexpr (KV_NEEDS_WZH) {
            kScaleGmTensor.offsetCalculator.Init(n2Size, headDim, *this->kvSeqParserPtr);
        } else {
            kScaleGmTensor.offsetCalculator.Init(batchSize, n2Size, kvSeqSize, headDim);
            kScaleGmTensor.offsetCalculator.Init(*this->kvSeqParserPtr);
        }
    }

    __aicore__ inline void InitVScaleBuffer(uint32_t batchSize, uint32_t kvSeqSize, uint32_t n2Size,
                                            uint32_t kvCacheBlockSize, uint32_t headDim,
                                            FaGmTensorVScale& vScaleGmTensor, __gm__ uint8_t* gm)
    {
        vScaleGmTensor.gmTensor.SetGlobalBuffer((__gm__ SCALE_T*)gm);
        if constexpr (GmLayoutParams<V_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_BNBD) {
            vScaleGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, headDim, blockTableGm,
                                                 constInfo.maxBlockNumPerBatch, constInfo.vDescaleStrides.bnStride,
                                                 constInfo.vDescaleStrides.n2Stride);
        } else if constexpr (GmLayoutParams<V_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_V_SCALE_PA_NZ) {
            uint32_t d0 = 16;
            uint32_t d1 = headDim / d0;
            vScaleGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, d1, d0, blockTableGm,
                                                 constInfo.maxBlockNumPerBatch, constInfo.vDescaleStrides.bnStride,
                                                 constInfo.vDescaleStrides.n2Stride);
        } else if constexpr (KV_NEEDS_WZH) {
            vScaleGmTensor.offsetCalculator.Init(n2Size, headDim, *this->kvSeqParserPtr);
        } else {
            vScaleGmTensor.offsetCalculator.Init(batchSize, n2Size, kvSeqSize, headDim);
            vScaleGmTensor.offsetCalculator.Init(*this->kvSeqParserPtr);
        }
    }

    __aicore__ inline void AllocEventID()
    {
        // 生产者 wait 消费者
        CrossCoreSetFlag<SYNC_MODE, PIPE_MTE1>(FLAG_ID_C2_V1_PING); // C2.MTE1 trigger V1.MTE3
        CrossCoreSetFlag<SYNC_MODE, PIPE_MTE1>(FLAG_ID_C2_V1_PONG);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_Q_MTE1_MTE2_PING); // C1
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_Q_MTE1_MTE2_PONG); // C1
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_K_MTE1_MTE2_PING);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_K_MTE1_MTE2_PONG);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID_C1_M_MTE1_PING);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID_C1_M_MTE1_PONG);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID_C1_M_MTE1_Q);
        SetFlag<HardEvent::FIX_M>(EVENT_ID_C1_FIX_M_PING);
        SetFlag<HardEvent::FIX_M>(EVENT_ID_C1_FIX_M_PONG);

        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_V_MTE1_MTE2_PING); // C2
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_V_MTE1_MTE2_PONG);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID_C2_M_MTE1_PING);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID_C2_M_MTE1_PONG);
        SetFlag<HardEvent::FIX_M>(EVENT_ID_C2_FIX_M);
    }

    __aicore__ inline void FreeEventID()
    {
        CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(FLAG_ID_V1_C1_BUFFER0); // V1.calc trigger C1.Fix
        CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(FLAG_ID_V1_C1_BUFFER1);
        CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(FLAG_ID_V1_C1_BUFFER2);
        CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(FLAG_ID_V1_C1_BUFFER3);
        CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(FLAG_ID_V2_C2);     // V2.calc trigger C2.Fix
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID_Q_MTE1_MTE2_PING); // C1
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID_Q_MTE1_MTE2_PONG); // C1
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID_K_MTE1_MTE2_PING);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID_K_MTE1_MTE2_PONG);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID_C1_M_MTE1_PING);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID_C1_M_MTE1_PONG);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID_C1_M_MTE1_Q);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID_C1_FIX_M_PING);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID_C1_FIX_M_PONG);

        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID_V_MTE1_MTE2_PING); // C2
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID_V_MTE1_MTE2_PONG);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID_C2_M_MTE1_PING);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID_C2_M_MTE1_PONG);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID_C2_FIX_M);
    }

    // copy query with full s1g
    __aicore__ inline void CopyQuerySlice(RunInfoX& runInfo)
    {
        uint32_t dstStride = (runInfo.actMSize + 15) >> 4 << 4;
        FaL1Tensor<Q_T, L1Format::NZ> l1Tensor{.tensor = QTensor[runInfo.mloop % 2].template ReinterpretCast<Q_T>(),
                                               .rowCount = dstStride};
        GmCoordGs1Merge gmCoord{.bIdx = runInfo.bIdx,
                                .n2Idx = runInfo.realN2Idx,
                                .gS1Idx = runInfo.gS1Idx,
                                .dIdx = 0,
                                .gS1DealSize = runInfo.actMSize,
                                .dDealSize = dBaseSize};
        copyQueryGmToL1(l1Tensor, queryGm, gmCoord);
    }

    // copy query scale with full s1g
    __aicore__ inline void CopyQueryScaleSlice(RunInfoX& runInfo)
    {
        uint32_t dstStride = (runInfo.actMSize + 15) >> 4 << 4;
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{
            .tensor = QscaleTensor[runInfo.mloop % 2].template ReinterpretCast<SCALE_T>(), .rowCount = dstStride};
        GmCoordGs1Merge gmCoord{.bIdx = runInfo.bIdx,
                                .n2Idx = runInfo.realN2Idx,
                                .gS1Idx = runInfo.gS1Idx,
                                .dIdx = 0,
                                .gS1DealSize = runInfo.actMSize,
                                .dDealSize = dBaseSize / HIF4_GROUP_SIZE};
        copyQueryScaleGmToL1(l1Tensor, queryScaleGm, gmCoord);
    }

    // copy key with full s2
    __aicore__ inline void CopyKeySlice(uint32_t s2RealSize, RunInfoX& runInfo)
    {
        uint32_t dstStride = (s2RealSize + 15) >> 4 << 4;
        FaL1Tensor<KV_T, L1Format::NZ> l1Tensor{
            .tensor = KTensor[4 * (runInfo.loop % 2)].template ReinterpretCast<KV_T>(), .rowCount = dstStride};
        GmKvCoord gmCoord{.bIdx = runInfo.bIdx,
                          .n2Idx = runInfo.n2Idx,
                          .s2Idx = runInfo.s2Idx,
                          .dIdx = 0,
                          .s2DealSize = s2RealSize,
                          .dDealSize = dBaseSize};
        copyKvGmToL1(l1Tensor, keyGm, gmCoord);
    }

    // copy key scale with full s2
    __aicore__ inline void CopyKeyScaleSlice(uint32_t s2RealSize, RunInfoX& runInfo)
    {
        uint32_t dstStride = (s2RealSize + 15) >> 4 << 4;
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{
            .tensor = KscaleTensor[4 * (runInfo.loop % 2)].template ReinterpretCast<SCALE_T>(), .rowCount = dstStride};

        GmKvCoord gmCoord{.bIdx = runInfo.bIdx,
                          .n2Idx = runInfo.n2Idx,
                          .s2Idx = runInfo.s2Idx,
                          .dIdx = 0,
                          .s2DealSize = s2RealSize,
                          .dDealSize = dBaseSize / HIF4_GROUP_SIZE};
        copyKeyScaleGmToL1(l1Tensor, keyScaleGm, gmCoord);
    }

    // S2尾块补零(对齐ND V L1的 [d1][s2BaseSize行][32B] 布局):
    // BMM2按 trailing S2 向上对齐到64(HIF4_GROUP_SIZE)读取V, 多读出的行若为残留脏数据
    // (可能含非法hif4编码)会污染累加, 需在拷贝前清零。
    // 注意: V的行在L1按16行分形组织, InitConstValue的起始地址必须分形对齐; realK(如152)未必16对齐,
    // 故这里清零整个末尾64组[curPadK-64, curPadK)(64行/16对齐), 有效行随后被CopyValueSlice覆盖。
    __aicore__ inline void InitValueL1BufferNoTrans(const LocalTensor<INPUT_T>& valueL1, uint32_t realK)
    {
        uint32_t curPadK = (realK + HIF4_GROUP_SIZE - 1) / HIF4_GROUP_SIZE * HIF4_GROUP_SIZE;
        if (curPadK == realK) {
            return;
        }
        uint32_t zeroStartK = curPadK - HIF4_GROUP_SIZE; // 64行, 16行分形对齐
        InitConstValueParams<half> initConstValueParams;
        // 每个32B分形装64个hif4值, repeatTimes为N方向(D)的32B分形数
        initConstValueParams.repeatTimes = (dVBaseSize + 63U) / 64U;
        initConstValueParams.blockNum = HIF4_GROUP_SIZE;
        // 相邻D分形起始行跨距为s2BaseSize: 块周期 = blockNum + dstGap
        initConstValueParams.dstGap = s2BaseSize - HIF4_GROUP_SIZE;
        initConstValueParams.initValue = 0;
        InitConstValue(valueL1.template ReinterpretCast<half>()[zeroStartK * 16U], initConstValueParams);
    }

    // copy value with full s2
    __aicore__ inline void CopyValueSlice(RunInfoX& runInfo)
    {
        FaL1Tensor<KV_T, L1Format::NZ> l1Tensor{.tensor = VTensor[runInfo.loop % 2].template ReinterpretCast<KV_T>(),
                                                .rowCount = s2BaseSize};

        GmKvCoord gmCoord{.bIdx = runInfo.bIdx,
                          .n2Idx = runInfo.n2Idx,
                          .s2Idx = runInfo.s2Idx,
                          .dIdx = 0,
                          .s2DealSize = runInfo.actSingleLoopS2Size,
                          .dDealSize = dVBaseSize};
        copyKvGmToL1(l1Tensor, valueGm, gmCoord);
    }

    // copy value scale with full s2
    __aicore__ inline void CopyValueScaleSlice(RunInfoX& runInfo)
    {
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{
            .tensor = VscaleTensor[runInfo.loop % 2].template ReinterpretCast<SCALE_T>(),
            .rowCount = s2BaseSize / HIF4_GROUP_SIZE};

        GmKvCoord gmCoord{.bIdx = runInfo.bIdx,
                          .n2Idx = runInfo.n2Idx,
                          .s2Idx = runInfo.s2Idx / HIF4_GROUP_SIZE,
                          .dIdx = 0,
                          .s2DealSize = (runInfo.actSingleLoopS2Size + HIF4_GROUP_SIZE - 1) / HIF4_GROUP_SIZE,
                          .dDealSize = dVBaseSize};
        copyValueScaleGmToL1(l1Tensor, valueScaleGm, gmCoord);
    }

    /* 针对S1Base=64, 子轮S2=256(BASE_S2_C1_SIZE), D = 128场景, L1全载/L0全载, K * Q^T(K左矩阵驻L0A, Q右矩阵驻留L0B)
     */
    __aicore__ inline void IterateBmm1(RunInfoX& runInfo, uint32_t subLoop)
    {
        uint32_t c1v1Loop = CeilDiv(runInfo.actSingleLoopS2Size, BASE_S2_C1_SIZE);
        if (subLoop == 0) {
            // 本组实际需要的行数: 超出actSingleLoopS2Size的部分不搬运, 上限4个基本块
            uint32_t s2DataCopySize = runInfo.actSingleLoopS2Size;
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID_K_MTE1_MTE2_PING + runInfo.loop % DB);
            CopyKeySlice(s2DataCopySize, runInfo);
            CopyKeyScaleSlice(s2DataCopySize, runInfo);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID_K_MTE2_MTE1_PING + runInfo.loop % DB);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID_K_MTE2_MTE1_PING + runInfo.loop % DB);
        }
        uint32_t s2CalcSize = BASE_S2_C1_SIZE;
        if (unlikely(subLoop == c1v1Loop - 1)) {
            s2CalcSize = runInfo.actSingleLoopS2Size - (c1v1Loop - 1) * BASE_S2_C1_SIZE;
        }
        if (unlikely(runInfo.isFirstS2Loop && subLoop == 0)) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID_Q_MTE1_MTE2_PING + runInfo.mloop % DB);
            CopyQuerySlice(runInfo);
            CopyQueryScaleSlice(runInfo);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID_Q_MTE2_MTE1_PING + runInfo.mloop % DB);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID_Q_MTE2_MTE1_PING + runInfo.mloop % DB);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID_C1_M_MTE1_Q); // souter之间的Q mte1等cube

            // K为左矩阵(A侧, L0A), Q为右矩阵(B侧, L0B): C[S2, S1] = K[S2, D] * Q[S1, D]^T
            MatmulMxHiF4Bmm1NdFirst<INPUT_T, INPUT_T, float, bfloat16_t, bfloat16_t, BASE_S2_C1_SIZE, mBaseSize,
                                    dBaseSize>(
                KTensor[(runInfo.loop % 2) * 4 + subLoop].template ReinterpretCast<INPUT_T>(),
                QTensor[runInfo.mloop % DB].template ReinterpretCast<INPUT_T>(),
                KscaleTensor[(runInfo.loop % 2) * 4 + subLoop].template ReinterpretCast<bfloat16_t>(),
                QscaleTensor[runInfo.mloop % DB].template ReinterpretCast<bfloat16_t>(), mmKL0ATensors[subLoop % DB],
                mmQL0BTensor, mm1L0CTensors[subLoop % DB], subLoop, runInfo.actMSize, s2CalcSize,
                runInfo.actSingleLoopS2Size);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_Q_MTE1_MTE2_PING + runInfo.mloop % DB);
        } else {
            MatmulMxHiF4Bmm1Nd<INPUT_T, INPUT_T, float, bfloat16_t, bfloat16_t, BASE_S2_C1_SIZE, mBaseSize, dBaseSize>(
                KTensor[(runInfo.loop % 2) * 4 + subLoop].template ReinterpretCast<INPUT_T>(),
                QTensor[runInfo.mloop % DB].template ReinterpretCast<INPUT_T>(),
                KscaleTensor[(runInfo.loop % 2) * 4 + subLoop].template ReinterpretCast<bfloat16_t>(),
                QscaleTensor[runInfo.mloop % DB].template ReinterpretCast<bfloat16_t>(), mmKL0ATensors[subLoop % DB],
                mmQL0BTensor, mm1L0CTensors[subLoop % DB], subLoop, runInfo.actMSize, s2CalcSize,
                runInfo.actSingleLoopS2Size);
        }
        if (subLoop == c1v1Loop - 1) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_K_MTE1_MTE2_PING + runInfo.loop % DB);
        }
        if (runInfo.isLastS2Loop && subLoop == c1v1Loop - 1) {
            SetFlag<HardEvent::M_MTE1>(EVENT_ID_C1_M_MTE1_Q);
        }
        CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(FLAG_ID_V1_C1_BUFFER0 + subLoop % BUFFER_CNT4); // V1.calc trigger C1.Fix
        WaitFlag<HardEvent::M_FIX>(EVENT_ID_C1_M_FIX_PING + subLoop % DB);
        FixpipeMm1(mm1ResUBs[subLoop % BUFFER_CNT4], mm1L0CTensors[subLoop % DB], runInfo.actMSize, s2CalcSize);
        SetFlag<HardEvent::FIX_M>(EVENT_ID_C1_FIX_M_PING + subLoop % DB);
        CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(FLAG_ID_C1_V1); // C1.Fix trigger V1.calc
    }

    __aicore__ inline void FixpipeMm1(const LocalTensor<half>& dstTensor, const LocalTensor<float>& l0C,
                                      uint32_t s1RealSize, uint32_t s2RealSize)
    {
        FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> fixpipeParams;
        fixpipeParams.nSize = (s1RealSize + 15) >> 4 << 4; // 15: 对齐到16element, 4: 2^4=16
        fixpipeParams.mSize = (s2RealSize + 15) >> 4 << 4; // 15: 对齐到16element, 4: 2^4=16
        fixpipeParams.srcStride = (s2RealSize + 15) >> 4 << 4;
        const uint32_t UB_BANK_STRIDE = 1024; // 解bank冲突: 行距1024B, 每行只写512B(nSize个half), 成对buffer交错复用
        fixpipeParams.dstStride = UB_BANK_STRIDE / sizeof(half); // 单位element
        fixpipeParams.params.dnNum = 1;
        fixpipeParams.params.srcNzMatrixStride = 0;
        fixpipeParams.params.dstDnMatrixStride = 0;
        fixpipeParams.params.srcNzC0Stride = 1; // 解决：loop0_src_std should not be zero when nz2dn transform
        fixpipeParams.dualDstCtl = 0;           // 单目标模式
        fixpipeParams.unitFlag = 0;
        fixpipeParams.quantPre = QuantMode_t::QF322F16_PRE;
        float deScaleValue = constInfo.scaleValue; // 根号d=128分之一
        fixpipeParams.deqScalar = static_cast<uint64_t>(*reinterpret_cast<int32_t*>(&deScaleValue));

        Fixpipe<half, float, PFA_CFG_COLUMN_MAJOR_UB>(dstTensor, l0C, fixpipeParams);
    }

    __aicore__ inline void IterateBmm2(RunInfoX& runInfo)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID_V_MTE1_MTE2_PING + (runInfo.loop % DB));
        InitValueL1BufferNoTrans(VTensor[runInfo.loop % DB].template ReinterpretCast<INPUT_T>(),
                                 runInfo.actSingleLoopS2Size);
        // AscendC::PipeBarrier<PIPE_MTE2>();
        CopyValueSlice(runInfo);
        CopyValueScaleSlice(runInfo);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID_V_MTE2_MTE1_PING + (runInfo.loop % DB));
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID_V_MTE2_MTE1_PING + (runInfo.loop % DB));
        WaitFlag<HardEvent::FIX_M>(EVENT_ID_C2_FIX_M);
        CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE1>(FLAG_ID_V1_C2_PING + (runInfo.loop % DB)); // V1.MTE3 trigger C2.MTE1

        uint32_t s2RealSize = runInfo.actSingleLoopS2Size;
        uint32_t basekCnt = s2RealSize / BASE_K_BMM2;
        uint32_t pTensorIdx = 4 * (runInfo.loop % DB);
        uint32_t pScaleIdx = runInfo.loop % DB;
        LocalTensor<INPUT_T> mmVL1Tensor = VTensor[runInfo.loop % DB].template ReinterpretCast<INPUT_T>();
        LocalTensor<bfloat16_t> mmVscaleL1Tensor =
            VscaleTensor[runInfo.loop % DB].template ReinterpretCast<bfloat16_t>();
        for (uint32_t kIdx = 0; kIdx < (basekCnt); kIdx++) { // 4次mmad
            LocalTensor<mx_fp8_e4m3_t> mmPL0ATensor =
                mmPL0ATensors[kIdx % DB].template ReinterpretCast<mx_fp8_e4m3_t>();
            // mm2: P为左矩阵(A侧, L0A), V为右矩阵(B侧, L0B): O[S1, D] = P[S1, S2] * V[S2, D]
            MatmulMxfp8HiF4Bmm2Nd<fp8_e4m3fn_t, INPUT_T, float, fp8_e8m0_t, bfloat16_t, mBaseSize, dBaseSize,
                                  BASE_K_BMM2>(
                this->PTensor[pTensorIdx][mBaseSize * BASE_K_BMM2 * kIdx].template ReinterpretCast<fp8_e4m3fn_t>(),
                mmVL1Tensor,
                this->PscaleTensor[pScaleIdx][mBaseSize * BASE_K_BMM2 / MXFP_GROUP_SIZE * kIdx]
                    .template ReinterpretCast<fp8_e8m0_t>(),
                mmVscaleL1Tensor, mmPL0ATensor, mmVL0BTensors[kIdx % DB], mm2L0CTensor, kIdx, runInfo.actMSize,
                s2BaseSize);
        }
        if (s2RealSize % BASE_K_BMM2 != 0) {
            uint32_t tailS2 = s2RealSize - basekCnt * BASE_K_BMM2;
            uint32_t tailS2Align64 = (tailS2 + 63) >> 6 << 6; // 64个hif4对应一个quant scale
            LocalTensor<mx_fp8_e4m3_t> mmPL0ATensor =
                mmPL0ATensors[basekCnt % DB].template ReinterpretCast<mx_fp8_e4m3_t>();
            // V/Vscale L1均为整块大NZ矩阵, 由MatmulMxfp8HiF4Bmm2NdTail按kIdx=basekCnt导航, 无需在此手动切片
            MatmulMxfp8HiF4Bmm2NdTail<fp8_e4m3fn_t, INPUT_T, float, fp8_e8m0_t, bfloat16_t, mBaseSize, dBaseSize,
                                      BASE_K_BMM2>(
                this->PTensor[pTensorIdx][mBaseSize * BASE_K_BMM2 * basekCnt].template ReinterpretCast<fp8_e4m3fn_t>(),
                mmVL1Tensor,
                this->PscaleTensor[pScaleIdx][mBaseSize * BASE_K_BMM2 / MXFP_GROUP_SIZE * basekCnt]
                    .template ReinterpretCast<fp8_e8m0_t>(),
                mmVscaleL1Tensor, mmPL0ATensor, this->mmVL0BTensors[basekCnt % DB], this->mm2L0CTensor,
                this->RowSumFullOneVandScale, basekCnt, runInfo.actMSize, s2BaseSize, tailS2Align64);
        }
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_V_MTE1_MTE2_PING + (runInfo.loop % DB));
        CrossCoreSetFlag<SYNC_MODE, PIPE_MTE1>(FLAG_ID_C2_V1_PING + (runInfo.loop % DB)); // C2.MTE1 trigger V1.MTE3
        SetFlag<HardEvent::M_FIX>(EVENT_ID_C2_M_FIX);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID_C2_M_FIX);
        CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(FLAG_ID_V2_C2); // V2.calc trigger C2.Fix
        FixpipeMm2(this->mm2ResUB, this->rowSumNewUB, this->mm2L0CTensor, runInfo);
        SetFlag<HardEvent::FIX_M>(EVENT_ID_C2_FIX_M);
        CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(FLAG_ID_C2_V2); // C2.Fix trigger V2.calc
    }

    __aicore__ inline void FixpipeMm2(const LocalTensor<float>& mm2ResTensor, const LocalTensor<float>& rowSumNewTensor,
                                      const LocalTensor<float>& l0C, RunInfoX& runInfo)
    {
        uint32_t actMSizeAlign = (runInfo.actMSize + 15) >> 4 << 4;
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParamsND; // 使能NZ2ND，输出数据格式为ND格式
        fixpipeParamsND.nSize = dBaseSize;                       // UB行内连续长度 = D
        fixpipeParamsND.mSize = actMSizeAlign;                   // UB行数 = S1
        fixpipeParamsND.srcStride = fixpipeParamsND.mSize;       // 源NZ矩阵M方向(S1)大小, 单位C0_size
        fixpipeParamsND.dstStride = fixpipeParamsND.nSize;       // UB行距 = D, 单位element
        fixpipeParamsND.params.ndNum = 1;
        fixpipeParamsND.params.srcNdStride = 0;
        fixpipeParamsND.params.dstNdStride = 0;
        fixpipeParamsND.unitFlag = 0;
        Fixpipe<float, float, BMM2_FIXPIPE_CONFIG>(mm2ResTensor, l0C, fixpipeParamsND);

        FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> fixpipeParamsDN;
        fixpipeParamsDN.nSize = 8; // 8: 使能channelSplit功能，nSize必须为8的倍数
        fixpipeParamsDN.mSize = actMSizeAlign;
        fixpipeParamsDN.srcStride = fixpipeParamsDN.mSize;
        fixpipeParamsDN.dstStride = fixpipeParamsDN.mSize;
        fixpipeParamsDN.params.dnNum = 1;
        fixpipeParamsDN.params.srcNzMatrixStride = 0;
        fixpipeParamsDN.params.dstDnMatrixStride = 0;
        fixpipeParamsDN.params.srcNzC0Stride = 1; // 解决：loop0_src_std should not be zero when nz2dn transform.
        fixpipeParamsDN.dualDstCtl = 0;           // 单目标模式
        fixpipeParamsDN.unitFlag = 0;
        Fixpipe<float, float, PFA_CFG_COLUMN_MAJOR_UB>(rowSumNewTensor, l0C[actMSizeAlign * dBaseSize],
                                                       fixpipeParamsDN);
    }
}; // FAFullQuantMxBlockCube

template <typename INPUT_T, typename T, LayOutTypeEnum layout = LayOutTypeEnum::None,
          S1TemplateType s1TemplateType = S1TemplateType::Aligned128,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128,
          DTemplateType dTemplateType = DTemplateType::Aligned128,
          DTemplateType dVTemplateType = DTemplateType::Aligned128, uint8_t KvLayoutType = 0, bool useDn = false>
class QuantFlashAttnBlockCubeHifp4NdDummy {
public:
    static constexpr uint32_t mBaseSize = (uint32_t)s1TemplateType;
    static constexpr uint32_t s2BaseSize = (uint32_t)s2TemplateType;
    static constexpr uint32_t dBaseSize = (uint32_t)dTemplateType;
    static constexpr uint32_t dVBaseSize = (uint32_t)dVTemplateType;
    static constexpr LayOutTypeEnum LAYOUT = layout;
    static constexpr bool PAGE_ATTENTION = (KvLayoutType > 0);
    static constexpr bool BMM2_TOUB = true;
    static constexpr bool USE_DN = useDn;

    using Q_T = INPUT_T;
    using KV_T = INPUT_T;
    using MM_T = T;
    using mm2ResPos = typename std::conditional<BMM2_TOUB, Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>,
                                                Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_FORWARD>>::type;

    using MM1_DBUF_T = Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>;
    using MM2_ABUF_POLICY_T = BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD>;
    using MM2_ABUF_T = Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD>;

    using ConstInfoX = ConstInfo_t;
    __aicore__ inline QuantFlashAttnBlockCubeHifp4NdDummy(ConstInfoX& constInfo){};
};
} // namespace BaseApi

#endif // QUANT_FLASH_ATTN_BLOCK_CUBE_HIFP4_ND_H_
