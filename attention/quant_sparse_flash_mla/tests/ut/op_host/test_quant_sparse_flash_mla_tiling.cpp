/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdint>
#include <iostream>
#include <gtest/gtest.h>
#include "base/registry/op_impl_space_registry_v2.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../sparse_flash_mla/tests/ut/op_host/smla_pa_stride_test.h"
#include "../../../../sparse_flash_mla/tests/ut/op_host/test_sparse_flash_mla_tiling.h"

using namespace std;

// Tiling cases for QuantSparseFlashMla
class QuantSparseFlashMlaTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "QuantSparseFlashMlaTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "QuantSparseFlashMlaTiling TearDown" << std::endl;
    }
};

namespace {
constexpr uint64_t SKIP_TILING_KEY = UINT64_MAX;
constexpr uint64_t TOPK_OFFSET_ORI_CMP_SPARSE_TILING_KEY = 1050626U;
constexpr int64_t kBatchSize = 4;
constexpr int64_t kNumHeadsKv = 1;
constexpr int64_t kMetadataSize = optiling::GetSmlaMetadataSize(80, 80);

struct QSmlaCase {
    std::string socVersion = "Ascend950";
    std::vector<int64_t> qShape = {512, 64, 512};
    std::vector<int64_t> oriKvShape = {128, 128, 1, 512};
    std::vector<int64_t> cmpKvShape = {};
    std::vector<int64_t> oriKvStride;
    std::vector<int64_t> cmpKvStride;
    std::vector<int64_t> qDescaleShape = {1};
    std::vector<int64_t> oriKvDescaleShape = {1};
    std::vector<int64_t> cmpKvDescaleShape = {};
    std::vector<int64_t> oriSparseIndicesShape = {};
    std::vector<int64_t> cmpSparseIndicesShape = {};
    std::vector<int64_t> oriBlockTableShape = {4, 32};
    std::vector<int64_t> cmpBlockTableShape = {};
    std::vector<int64_t> cuSeqLensQShape = {5};
    std::vector<int64_t> cuSeqLensOriKvShape = {};
    std::vector<int64_t> cuSeqLensCmpKvShape = {};
    std::vector<int64_t> sequsedQShape = {};
    std::vector<int64_t> sequsedOriKvShape = {4};
    std::vector<int64_t> sequsedCmpKvShape = {};
    std::vector<int64_t> cmpResidualKvShape = {};
    std::vector<int64_t> oriTopkLengthShape = {};
    std::vector<int64_t> cmpTopkLengthShape = {};
    std::vector<int64_t> sinksShape = {64};
    std::vector<int64_t> metadataShape = {2048};
    ge::DataType qType = ge::DT_HIFLOAT8;
    ge::DataType kvType = ge::DT_HIFLOAT8;
    ge::DataType descaleType = ge::DT_FLOAT;
    ge::DataType outType = ge::DT_BF16;
    ge::DataType sinksType = ge::DT_FLOAT;
    std::string layoutQ = "TND";
    std::string layoutKv = "PA_BBND";
    int64_t quantMode = 1;
    int64_t cmpRatio = 1;
    int64_t oriMaskMode = 4;
    int64_t cmpMaskMode = 0;
    int64_t oriWinLeft = 127;
    int64_t oriWinRight = 0;
    int64_t topkValueMode = 1;
};

gert::StorageShape ToStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    if (dims.empty()) {
        return shape;
    }
    shape.MutableShape().SetDimNum(dims.size());
    shape.MutableStorageShape().SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); i++) {
        shape.MutableShape().SetDim(i, dims[i]);
        shape.MutableStorageShape().SetDim(i, dims[i]);
    }
    return shape;
}

gert::TilingContextPara::TensorDescription Desc(const std::vector<int64_t>& dims, ge::DataType dtype)
{
    return gert::TilingContextPara::TensorDescription(ToStorageShape(dims), dtype, ge::FORMAT_ND);
}

void RunQSmlaTilingCase(const QSmlaCase& c, ge::graphStatus expect, uint64_t expectTilingKey = SKIP_TILING_KEY)
{
    struct QSMLACompileInfo {
    } compileInfo;
    int64_t cuSeqLensQData[] = {0, 128, 256, 384, 512};
    int64_t seqUsedOriKvData[] = {4096, 4096, 4096, 4096};
    int64_t seqUsedCmpKvData[] = {4096, 4096, 4096, 4096};
    int64_t cmpResidualKvData[] = {0, 0, 0, 0};
    int64_t metadataData[kMetadataSize] = {0};
    smla_ut::InitMetadataGm(reinterpret_cast<int32_t*>(metadataData), static_cast<uint32_t>(kBatchSize),
                            static_cast<uint32_t>(kNumHeadsKv));
    gert::TilingContextPara tilingContextPara(
        "QuantSparseFlashMla",
        {Desc(c.qShape, c.qType),
         smla_ut::WithStride(Desc(c.oriKvShape, c.kvType), c.oriKvStride),
         smla_ut::WithStride(Desc(c.cmpKvShape, c.kvType), c.cmpKvStride),
         Desc(c.qDescaleShape, c.descaleType),
         Desc(c.oriKvDescaleShape, c.descaleType),
         Desc(c.cmpKvDescaleShape, c.descaleType),
         Desc(c.oriSparseIndicesShape, ge::DT_INT32),
         Desc(c.cmpSparseIndicesShape, ge::DT_INT32),
         Desc(c.oriBlockTableShape, ge::DT_INT32),
         Desc(c.cmpBlockTableShape, ge::DT_INT32),
         gert::TilingContextPara::TensorDescription(ToStorageShape(c.cuSeqLensQShape), ge::DT_INT32, ge::FORMAT_ND,
                                                    true, cuSeqLensQData),
         Desc(c.cuSeqLensOriKvShape, ge::DT_INT32),
         Desc(c.cuSeqLensCmpKvShape, ge::DT_INT32),
         Desc(c.sequsedQShape, ge::DT_INT32),
         gert::TilingContextPara::TensorDescription(ToStorageShape(c.sequsedOriKvShape), ge::DT_INT32, ge::FORMAT_ND,
                                                    true, seqUsedOriKvData),
         gert::TilingContextPara::TensorDescription(ToStorageShape(c.sequsedCmpKvShape), ge::DT_INT32, ge::FORMAT_ND,
                                                    true, seqUsedCmpKvData),
         gert::TilingContextPara::TensorDescription(ToStorageShape(c.cmpResidualKvShape), ge::DT_INT32, ge::FORMAT_ND,
                                                    true, cmpResidualKvData),
         Desc(c.oriTopkLengthShape, ge::DT_INT32),
         Desc(c.cmpTopkLengthShape, ge::DT_INT32),
         Desc(c.sinksShape, c.sinksType),
         gert::TilingContextPara::TensorDescription(ToStorageShape(c.metadataShape), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    metadataData)},
        {Desc(c.qShape, c.outType), Desc({1}, ge::DT_FLOAT)},
        {{"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(c.quantMode)},
         {"softmax_scale", Ops::Transformer::AnyValue::CreateFrom<float>(0.04419417381615906f)},
         {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(c.cmpRatio)},
         {"ori_mask_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(c.oriMaskMode)},
         {"cmp_mask_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(c.cmpMaskMode)},
         {"ori_win_left", Ops::Transformer::AnyValue::CreateFrom<int64_t>(c.oriWinLeft)},
         {"ori_win_right", Ops::Transformer::AnyValue::CreateFrom<int64_t>(c.oriWinRight)},
         {"layout_q", Ops::Transformer::AnyValue::CreateFrom<std::string>(c.layoutQ)},
         {"layout_kv", Ops::Transformer::AnyValue::CreateFrom<std::string>(c.layoutKv)},
         {"topk_value_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(c.topkValueMode)},
         {"return_softmax_lse", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &compileInfo, c.socVersion, 56, 262144);
    ExecuteTestCase(tilingContextPara, expect, expectTilingKey);
}
} // namespace

TEST_F(QuantSparseFlashMlaTiling, test_tiling_pa_kv_strides)
{
    QSmlaCase testCase;
    testCase.cmpKvDescaleShape = {1};
    for (const auto* soc : {"Ascend950", "Ascend960DT", "Ascend960PR"}) {
        SCOPED_TRACE(soc);
        testCase.socVersion = soc;
        smla_ut::RunPaKvStrideCases(testCase, RunQSmlaTilingCase, INT32_MAX);
    }
}

// SWA only, ori_kv hif8, TND/PA_BBND success
TEST_F(QuantSparseFlashMlaTiling, test_tiling_swa_only_ori_kv_tnd_pa_nd_success)
{
    QSmlaCase c;
    RunQSmlaTilingCase(c, ge::GRAPH_SUCCESS);
}

TEST_F(QuantSparseFlashMlaTiling, test_tiling_960_swa_only_ori_kv_tnd_pa_nd_success)
{
    QSmlaCase c;
    c.socVersion = "Ascend960DT";
    RunQSmlaTilingCase(c, ge::GRAPH_SUCCESS);
}

// HCA with ori and cmp kv, TND/PA_BBND success
TEST_F(QuantSparseFlashMlaTiling, test_tiling_hca_ori_and_cmp_kv_tnd_pa_nd_success)
{
    QSmlaCase c;
    c.cmpKvShape = {32, 128, 1, 512};
    c.cmpKvDescaleShape = {1};
    c.cmpBlockTableShape = {4, 8};
    c.sequsedCmpKvShape = {4};
    c.cmpResidualKvShape = {4};
    c.cmpRatio = 128;
    c.cmpMaskMode = 3;
    RunQSmlaTilingCase(c, ge::GRAPH_SUCCESS);
}

// CSA with sparse indices, TND/PA_BBND success
TEST_F(QuantSparseFlashMlaTiling, test_tiling_csa_with_sparse_indices_tnd_pa_nd_success)
{
    QSmlaCase c;
    c.cmpKvShape = {32, 128, 1, 512};
    c.cmpKvDescaleShape = {1};
    c.oriSparseIndicesShape = {512, 1, 512};
    c.cmpBlockTableShape = {4, 8};
    c.sequsedCmpKvShape = {4};
    c.cmpResidualKvShape = {4};
    c.cmpRatio = 4;
    c.cmpMaskMode = 3;
    RunQSmlaTilingCase(c, ge::GRAPH_SUCCESS);
}

// topk_value_mode=2 is only supported for PA_BBND KV layout.
TEST_F(QuantSparseFlashMlaTiling, test_tiling_topk_offset_non_pa_failed)
{
    QSmlaCase c;
    c.oriKvShape = {512, 1, 512};
    c.oriSparseIndicesShape = {512, 1, 512};
    c.oriBlockTableShape = {};
    c.cuSeqLensOriKvShape = {5};
    c.layoutKv = "TND";
    c.topkValueMode = 2;
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// At least one KV path must be sparse when topk_value_mode=2.
TEST_F(QuantSparseFlashMlaTiling, test_tiling_topk_offset_without_sparse_indices_failed)
{
    QSmlaCase c;
    c.topkValueMode = 2;
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// TND q + TND ori_kv success
TEST_F(QuantSparseFlashMlaTiling, test_tiling_swa_tnd_kv_success)
{
    QSmlaCase c;
    c.oriKvShape = {512, 1, 512};
    c.oriBlockTableShape = {};
    c.cuSeqLensOriKvShape = {5};
    c.layoutKv = "TND";
    RunQSmlaTilingCase(c, ge::GRAPH_SUCCESS);
}

// quant_mode only supports 1
TEST_F(QuantSparseFlashMlaTiling, test_tiling_quant_mode_invalid_failed)
{
    QSmlaCase c;
    c.quantMode = 2;
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// q_descale is required when quant_mode=1
TEST_F(QuantSparseFlashMlaTiling, test_tiling_q_descale_missing_failed)
{
    QSmlaCase c;
    c.qDescaleShape = {};
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// ori_kv_descale is required when quant_mode=1
TEST_F(QuantSparseFlashMlaTiling, test_tiling_ori_kv_descale_missing_failed)
{
    QSmlaCase c;
    c.oriKvDescaleShape = {};
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// cmp_kv_descale must be present exactly when cmp_kv is present
TEST_F(QuantSparseFlashMlaTiling, test_tiling_cmp_kv_descale_missing_failed)
{
    QSmlaCase c;
    c.cmpKvShape = {32, 128, 1, 512};
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// descale dtype only supports float
TEST_F(QuantSparseFlashMlaTiling, test_tiling_descale_dtype_failed)
{
    QSmlaCase c;
    c.descaleType = ge::DT_FLOAT16;
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// descale shape size must be 1
TEST_F(QuantSparseFlashMlaTiling, test_tiling_descale_shape_failed)
{
    QSmlaCase c;
    c.qDescaleShape = {2};
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// unsupported q dtype should fail
TEST_F(QuantSparseFlashMlaTiling, test_tiling_unsupported_q_dtype_failed)
{
    QSmlaCase c;
    c.qType = ge::DT_FLOAT16;
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// ori_kv must be provided
TEST_F(QuantSparseFlashMlaTiling, test_tiling_ori_kv_null_failed)
{
    QSmlaCase c;
    c.oriKvShape = {};
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// q head num must be multiple of 64
TEST_F(QuantSparseFlashMlaTiling, test_tiling_n1_not_64_failed)
{
    QSmlaCase c;
    c.qShape = {512, 32, 512};
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// metadata is required
TEST_F(QuantSparseFlashMlaTiling, test_tiling_metadata_missing_failed)
{
    QSmlaCase c;
    c.metadataShape = {};
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// cu_seqlens_q is required when layout_q is TND
TEST_F(QuantSparseFlashMlaTiling, test_tiling_cu_seqlens_q_missing_failed)
{
    QSmlaCase c;
    c.cuSeqLensQShape = {};
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// seqused_ori_kv is required for PA_BBND layout
TEST_F(QuantSparseFlashMlaTiling, test_tiling_seqused_ori_kv_missing_failed)
{
    QSmlaCase c;
    c.sequsedOriKvShape = {};
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// ori_block_table is required for PA_BBND layout
TEST_F(QuantSparseFlashMlaTiling, test_tiling_ori_block_table_missing_failed)
{
    QSmlaCase c;
    c.oriBlockTableShape = {};
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// sinks must not be provided when ori_mask_mode is not the sinks mode
TEST_F(QuantSparseFlashMlaTiling, test_tiling_sinks_with_non_sink_mask_failed)
{
    QSmlaCase c;
    c.oriMaskMode = 0;
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// unsupported attn_out dtype should fail
TEST_F(QuantSparseFlashMlaTiling, test_tiling_out_dtype_failed)
{
    QSmlaCase c;
    c.outType = ge::DT_FLOAT16;
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// BSND q + PA_BBND ori_kv success
TEST_F(QuantSparseFlashMlaTiling, test_tiling_swa_bsnd_q_success)
{
    QSmlaCase c;
    c.qShape = {4, 128, 64, 512};
    c.cuSeqLensQShape = {};
    c.layoutQ = "BSND";
    RunQSmlaTilingCase(c, ge::GRAPH_SUCCESS);
}

// BSND q + BSND ori_kv success
TEST_F(QuantSparseFlashMlaTiling, test_tiling_swa_bsnd_kv_success)
{
    QSmlaCase c;
    c.qShape = {4, 128, 64, 512};
    c.oriKvShape = {4, 128, 1, 512};
    c.oriBlockTableShape = {};
    c.cuSeqLensQShape = {};
    c.layoutQ = "BSND";
    c.layoutKv = "BSND";
    RunQSmlaTilingCase(c, ge::GRAPH_SUCCESS);
}

// ori_topk_length is allowed when ori_mask_mode=0 and ori_sparse_indices is present
TEST_F(QuantSparseFlashMlaTiling, test_tiling_ori_topk_length_mask_zero_success)
{
    QSmlaCase c;
    c.oriSparseIndicesShape = {512, 1, 512};
    c.oriTopkLengthShape = {512, 1};
    c.oriMaskMode = 0;
    c.oriWinLeft = -1;
    c.oriWinRight = -1;
    RunQSmlaTilingCase(c, ge::GRAPH_SUCCESS);
}

// ori_topk_length is required when ori_mask_mode=0 and ori_sparse_indices is present
TEST_F(QuantSparseFlashMlaTiling, test_tiling_ori_sparse_without_topk_length_failed)
{
    QSmlaCase c;
    c.oriSparseIndicesShape = {512, 1, 512};
    c.oriMaskMode = 0;
    c.oriWinLeft = -1;
    c.oriWinRight = -1;
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// ori_topk_length is not allowed when ori_mask_mode is not 0
TEST_F(QuantSparseFlashMlaTiling, test_tiling_ori_topk_length_mask_nonzero_failed)
{
    QSmlaCase c;
    c.oriSparseIndicesShape = {512, 1, 512};
    c.oriTopkLengthShape = {512, 1};
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// ori_topk_length is not allowed when ori_sparse_indices is absent
TEST_F(QuantSparseFlashMlaTiling, test_tiling_ori_topk_length_without_sparse_failed)
{
    QSmlaCase c;
    c.oriTopkLengthShape = {512, 1};
    c.oriMaskMode = 0;
    c.oriWinLeft = -1;
    c.oriWinRight = -1;
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// cmp_topk_length is allowed when cmp_mask_mode=0 and cmp_sparse_indices is present
TEST_F(QuantSparseFlashMlaTiling, test_tiling_cmp_topk_length_mask_zero_success)
{
    QSmlaCase c;
    c.cmpKvShape = {32, 128, 1, 512};
    c.cmpKvDescaleShape = {1};
    c.cmpSparseIndicesShape = {512, 1, 512};
    c.cmpTopkLengthShape = {512, 1};
    c.cmpBlockTableShape = {4, 8};
    c.sequsedCmpKvShape = {4};
    c.cmpRatio = 4;
    c.cmpMaskMode = 0;
    RunQSmlaTilingCase(c, ge::GRAPH_SUCCESS);
}

// cmp_topk_length is required when cmp_mask_mode=0 and cmp_sparse_indices is present
TEST_F(QuantSparseFlashMlaTiling, test_tiling_cmp_sparse_without_topk_length_failed)
{
    QSmlaCase c;
    c.cmpKvShape = {32, 128, 1, 512};
    c.cmpKvDescaleShape = {1};
    c.cmpSparseIndicesShape = {512, 1, 512};
    c.cmpBlockTableShape = {4, 8};
    c.sequsedCmpKvShape = {4};
    c.cmpRatio = 4;
    c.cmpMaskMode = 0;
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// cmp_topk_length is not allowed when cmp_mask_mode is not 0
TEST_F(QuantSparseFlashMlaTiling, test_tiling_cmp_topk_length_mask_nonzero_failed)
{
    QSmlaCase c;
    c.cmpKvShape = {32, 128, 1, 512};
    c.cmpKvDescaleShape = {1};
    c.cmpSparseIndicesShape = {512, 1, 512};
    c.cmpTopkLengthShape = {512, 1};
    c.cmpBlockTableShape = {4, 8};
    c.sequsedCmpKvShape = {4};
    c.cmpResidualKvShape = {4};
    c.cmpRatio = 4;
    c.cmpMaskMode = 3;
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// cmp_topk_length is not allowed when cmp_sparse_indices is absent
TEST_F(QuantSparseFlashMlaTiling, test_tiling_cmp_topk_length_without_sparse_failed)
{
    QSmlaCase c;
    c.cmpKvShape = {32, 128, 1, 512};
    c.cmpKvDescaleShape = {1};
    c.cmpTopkLengthShape = {512, 1};
    c.cmpBlockTableShape = {4, 8};
    c.sequsedCmpKvShape = {4};
    c.cmpMaskMode = 0;
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// ori_topk_length can replace seqused_ori_kv when ori_mask_mode=0 and ori_sparse_indices is present
TEST_F(QuantSparseFlashMlaTiling, test_tiling_ori_topk_length_omit_seqused_success)
{
    QSmlaCase c;
    c.oriSparseIndicesShape = {512, 1, 512};
    c.oriTopkLengthShape = {512, 1};
    c.oriMaskMode = 0;
    c.oriWinLeft = -1;
    c.oriWinRight = -1;
    c.sequsedOriKvShape = {};
    RunQSmlaTilingCase(c, ge::GRAPH_SUCCESS);
}

// cmp_topk_length can replace seqused_cmp_kv when cmp_mask_mode=0 and cmp_sparse_indices is present
TEST_F(QuantSparseFlashMlaTiling, test_tiling_cmp_topk_length_omit_seqused_success)
{
    QSmlaCase c;
    c.cmpKvShape = {32, 128, 1, 512};
    c.cmpKvDescaleShape = {1};
    c.cmpSparseIndicesShape = {512, 1, 512};
    c.cmpTopkLengthShape = {512, 1};
    c.cmpBlockTableShape = {4, 8};
    c.sequsedCmpKvShape = {};
    c.cmpRatio = 4;
    c.cmpMaskMode = 0;
    RunQSmlaTilingCase(c, ge::GRAPH_SUCCESS);
}

// unsupported layout_q should fail
TEST_F(QuantSparseFlashMlaTiling, test_tiling_invalid_layout_q_failed)
{
    QSmlaCase c;
    c.layoutQ = "BNSD";
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// unsupported layout_kv should fail
TEST_F(QuantSparseFlashMlaTiling, test_tiling_invalid_layout_kv_failed)
{
    QSmlaCase c;
    c.layoutKv = "BNSD";
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// cu_seqlens_q shape size must be greater than 1
TEST_F(QuantSparseFlashMlaTiling, test_tiling_cu_seqlens_q_shape_too_small_failed)
{
    QSmlaCase c;
    c.cuSeqLensQShape = {1};
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// unsupported NPU architecture should fail
TEST_F(QuantSparseFlashMlaTiling, test_tiling_unsupported_npu_arch_failed)
{
    QSmlaCase c;
    c.socVersion = "Ascend910B";
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// tiling entry must reject a null context
TEST_F(QuantSparseFlashMlaTiling, test_tiling_null_context_failed)
{
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("QuantSparseFlashMla");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    EXPECT_EQ(opImpl->tiling(nullptr), ge::GRAPH_FAILED);
}

// Attribute values exceeding int32 range must be rejected instead of silently truncated.
// ori_mask_mode: low 32 bits are 4 (valid Band mode) so the pre-fix uint32 parse would pass.
TEST_F(QuantSparseFlashMlaTiling, test_tiling_ori_mask_mode_over_int32_failed)
{
    QSmlaCase c;
    c.oriMaskMode = 0x100000004LL;
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// cmp_mask_mode: low 32 bits are 0 (valid), the pre-fix uint32 parse would pass.
TEST_F(QuantSparseFlashMlaTiling, test_tiling_cmp_mask_mode_over_int32_failed)
{
    QSmlaCase c;
    c.cmpMaskMode = 0x100000000LL;
    RunQSmlaTilingCase(c, ge::GRAPH_FAILED);
}

// ori_win_left：超过 int32 的窗口值饱和为 INT32_MAX，而不是报错。
// ori_win_left: values over int32 are saturated to INT32_MAX instead of being rejected.
TEST_F(QuantSparseFlashMlaTiling, test_tiling_ori_win_left_over_int32_clamped_success)
{
    QSmlaCase c;
    c.oriWinLeft = 0x10000007FLL;
    RunQSmlaTilingCase(c, ge::GRAPH_SUCCESS);
}

// ori_win_right：超过 int32 的窗口值饱和为 INT32_MAX，而不是报错。
// ori_win_right: values over int32 are saturated to INT32_MAX instead of being rejected.
TEST_F(QuantSparseFlashMlaTiling, test_tiling_ori_win_right_over_int32_clamped_success)
{
    QSmlaCase c;
    c.oriWinRight = 0x100000000LL;
    RunQSmlaTilingCase(c, ge::GRAPH_SUCCESS);
}
