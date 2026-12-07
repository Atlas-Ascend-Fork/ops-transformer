/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file quant_bmm_reduce_scatter_tiling.h
 * \brief
 */
#ifndef __QUANT_BMM_REDUCE_SCATTER_TILING_H__
#define __QUANT_BMM_REDUCE_SCATTER_TILING_H__
#include "../matmul_reduce_scatter_tiling_base_v2.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "../../../op_kernel/matmul_reduce_scatter_v2_c_tiling.h"
#include "quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_tiling.h"
#include "quant_batch_matmul_v3/op_host/op_tiling/arch35/adaptive_sliding_window_tiling.h"
#include "op_host/op_tiling/mc2_tiling_utils.h"
#include "op_kernel/mc2_tiling_struct.h"
#include "op_kernel/apace/tiling/matmul_tiling/quant_matmul_tiling.h"
#include "op_kernel/apace/kernel/fusions/matmul_reduce_scatter/quant_matmul_reduce_scatter_tiling_data.h"

namespace optiling {

class QuantBmmReduceScatterTiling : public MatmulReduceScatterTilingBase {
public:
    explicit QuantBmmReduceScatterTiling(gert::TilingContext* context);
    ~QuantBmmReduceScatterTiling() override = default;
    gert::TilingContext* GetContext() const
    {
        return context_;
    }
    mc2tiling::TilingArgs& GetArgs()
    {
        return args_;
    }
    const char* GetOpName() const
    {
        return opName_;
    }
    uint64_t GetMyWorkSpaceSize() const
    {
        return myWorkSpaceSize_;
    }
    uint64_t SetMyWorkSpaceSize(uint64_t workspaceSize)
    {
        return myWorkSpaceSize_ = workspaceSize;
    }
    uint64_t GetLibApiWorkSpaceSize() const
    {
        return libApiWorkSpaceSize_;
    }
    mc2tiling::Mc2QuantMode GetQuantMode() const
    {
        return quantMode_;
    }

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;
    CutResult GetTilingResult() override;

    ::TCubeTiling& MutableTCubeTileTilingData() const;
    DequantBmm::Mc2QuantBatchMatmulV3DataParams& MutableTCubeTilingParam() const;
    DequantBmm::Mc2L2cacheTileParams& MutableTCubeTilingL2cache() const;
    DequantBmm::Mc2SlidingWindowParams& MutableTCubeTilingSlidingWindow() const;

    ::TCubeTiling& MutableTCubeTailTilingData() const;
    DequantBmm::Mc2QuantBatchMatmulV3DataParams& MutableTailTCubeTilingParam() const;
    DequantBmm::Mc2L2cacheTileParams& MutableTailTCubeTilingL2cache() const;
    DequantBmm::Mc2SlidingWindowParams& MutableTailTCubeTilingSlidingWindow() const;

    Mc2Tiling::RCSTiling& MutableRCSTilingDataA5() const;

#if MC2_DFX_ENABLE
    ge::graphStatus BuildQuantWorkspaceLayout();
#endif
    ge::graphStatus DoApaceMxTiling();
    bool HiF4SceneParamCheck(const gert::StorageShape* x1ScaleShape, const gert::StorageShape* x2ScaleShape) const;
    ge::graphStatus DoAdaptSlidWindowTiling();
    ge::graphStatus SetMc2Hcomm();
    ge::graphStatus CheckInput() override;
    bool CommonParamCheck() const;
    bool PerblockSceneParamCheck(const gert::StorageShape* x1ScaleShape, const gert::StorageShape* x2ScaleShape) const;
    bool PertensorSceneParamCheck(const gert::StorageShape* x1ScaleShape, const gert::StorageShape* x2ScaleShape);
    bool MxfpSceneParamCheck(const gert::StorageShape* x1ScaleShape, const gert::StorageShape* x2ScaleShape);
    void SetScene();
    bool CheckPerblockM();
    ge::graphStatus AlignPerblockMTileToGroup();
    ge::graphStatus CheckGroupSize() const;
    ge::graphStatus CheckScale() const;
    ge::graphStatus CheckMxScaleDim(const gert::StorageShape* x1ScaleShape,
                                    const gert::StorageShape* x2ScaleShape) const;

    ge::graphStatus CheckHiF4GroupSize(uint64_t groupSizeM, uint64_t groupSizeN, uint64_t groupSizeK) const;
    ge::graphStatus CheckMxFpGroupSize(mc2tiling::Mc2MatmulShapeInfo& shapeInfo, uint64_t groupSizeM,
                                       uint64_t groupSizeN, uint64_t groupSizeK) const;
    ge::graphStatus CheckPerTensorGroupSize(int64_t groupSize) const;
    ge::graphStatus CheckPerBlockGroupSize(mc2tiling::Mc2MatmulShapeInfo& shapeInfo, uint64_t groupSizeM,
                                           uint64_t groupSizeN, uint64_t groupSizeK) const;

    ge::graphStatus CheckX1ScaleDim(uint64_t x1Dim0, uint64_t x1Dim1DivMxFp8Size, uint64_t x1ScaleDim0,
                                    uint64_t x1ScaleDim1, uint64_t x1ScaleDim2) const;
    ge::graphStatus CheckX2ScaleDimWhenNIsOne(uint64_t x1Dim1DivMxFp8Size, uint64_t x2ScaleDim0, uint64_t x2ScaleDim1,
                                              uint64_t x2ScaleDim2) const;
    ge::graphStatus CheckX2ScaleDimTransposed(uint64_t x2Dim0, uint64_t x2Dim1DivMxFp8Size, uint64_t x2ScaleDim0,
                                              uint64_t x2ScaleDim1, uint64_t x2ScaleDim2) const;
    ge::graphStatus CheckX2ScaleDimNonTransposed(uint64_t x2Dim0DivMxFp8Size, uint64_t x2Dim1, uint64_t x2ScaleDim0,
                                                 uint64_t x2ScaleDim1, uint64_t x2ScaleDim2) const;

    bool CheckMxFp4DtypeAndEven() const;
    bool CheckBiasForMxScene() const;
    bool HasNonEmptyBias() const;
    bool CheckHiF4OutputAndTranspose() const;
    bool CheckHiF4ScaleShapes(const gert::StorageShape* x1ScaleShape, const gert::StorageShape* x2ScaleShape) const;

    ge::graphStatus CheckScaleNullOrEmpty(const gert::StorageShape* x1ScaleShape,
                                          const gert::StorageShape* x2ScaleShape,
                                          const gert::CompileTimeTensorDesc* x1ScaleDesc,
                                          const gert::CompileTimeTensorDesc* x2ScaleDesc) const;
    ge::graphStatus CheckScaleDtypeSupport(const gert::CompileTimeTensorDesc* x1ScaleDesc,
                                           const gert::CompileTimeTensorDesc* x2ScaleDesc) const;
    ge::graphStatus CheckFp4ScaleConstraint(const gert::StorageShape* x1ScaleShape,
                                            const gert::StorageShape* x2ScaleShape,
                                            const gert::CompileTimeTensorDesc* x1ScaleDesc,
                                            const gert::CompileTimeTensorDesc* x2ScaleDesc) const;
    ge::graphStatus CheckHiF4ScaleConstraint(const gert::StorageShape* x1ScaleShape,
                                             const gert::StorageShape* x2ScaleShape,
                                             const gert::CompileTimeTensorDesc* x1ScaleDesc,
                                             const gert::CompileTimeTensorDesc* x2ScaleDesc) const;

    ge::graphStatus TrySetupPeerOnly(const char* group, uint8_t commEngine,
                                     AscendC::Mc2CcTilingConfig& mc2CcTilingConfig) const;
    ge::graphStatus SelectAndSetCommAlgo(const char* group, uint8_t commEngine,
                                         AscendC::Mc2CcTilingConfig& mc2CcTilingConfig);

    ge::graphStatus CheckApaceSplit(const Mc2Tiling::RCSTiling& cfg, uint64_t perRankM, uint64_t tileM,
                                    uint64_t tailM) const;
    void FillCommTiling(uint64_t tileM, uint64_t tailM);
    template <mm::DataType DT>
    void FillSwatTiling(uint64_t tileLogicalM, uint64_t tailLogicalM, bool setHiF4Enable);

private:
    Mc2Tiling::QuantBatchMatmulV3ReduceScatterTilingData quantBmmMatmulReducescatterTilingDataSelf_{};
    Mc2Tiling::QuantBatchMatmulV3ReduceScatterTilingData* quantBmmMatmulReducescatterTilingData_;
    uint64_t myWorkSpaceSize_{0U};
    mc2tiling::Mc2QuantMode quantMode_{mc2tiling::Mc2QuantMode::DEFAULT};
    bool isHiF4_{false};
    hcommMatmulReduceScatterV2TilingData apaceTilingData_{};
    bool isMxfp4_{false}; // MXFP4场景标志位
};

class QuantBmmReduceScatterHelper : public Mc2AdaptiveSlidingWindowTiling {
public:
    QuantBmmReduceScatterHelper(QuantBmmReduceScatterTiling& quantBmmReduceScatterTiling,
                                DequantBmm::Mc2QuantBatchMatmulV3TilingDataParams& data);
    const gert::Shape GetX1Shape(const size_t index) override;
    const gert::Shape GetX2Shape(const size_t index) override;
    const gert::Shape GetOutputShape(const size_t index) override;
    const gert::Shape& GetScaleShape(const size_t index) override;
    const gert::StorageShape* GetPertokenShape(const size_t index) override;
    const gert::StorageShape* GetBiasShape(const size_t index) override;
    const gert::StorageShape* GetOffsetShape(const size_t index) const;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoLibApiTiling() override;
    void PrintTilingInputParam(Mc2QuantBatchMatmulInfo& quantBatchMatmulInfo) const;
    void AnalyzeBatchInfo(const gert::Shape& oriShapeA, const gert::Shape& oriShapeB) override;
    ge::graphStatus PostTiling() override;
    void SetBatch();

private:
    QuantBmmReduceScatterTiling& tilingProcesser_;
    mc2tiling::TilingArgs& tilingArgs_;
    uint32_t batch1_{1};
    uint32_t batch2_{1};
    uint32_t batch3_{1};
    uint32_t batch4_{1};
    bool isSerial_{false};
};
} // namespace optiling

#endif //__QUANT_BMM_REDUCE_SCATTER_TILING_H__
