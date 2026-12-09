#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "../op_kernel/mla_prologue_mxfp8_tp4_contract.h"
#include <cstddef>
#include <initializer_list>

namespace ops {
namespace {
ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t* mAttr = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(0);
    const int64_t* tpAttr = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(1);
    if (mAttr == nullptr || tpAttr == nullptr || *mAttr < 0 || *tpAttr < 0 ||
        !dsv4_mla_contract::Supported(*mAttr, *tpAttr)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t qWidth = dsv4_mla_contract::QWidth(*tpAttr);
    const gert::Shape* const inputs[14] = {
        context->GetInputShape(0),  context->GetInputShape(1), context->GetInputShape(2),  context->GetInputShape(3),
        context->GetInputShape(4),  context->GetInputShape(5), context->GetInputShape(6),  context->GetInputShape(7),
        context->GetInputShape(8),  context->GetInputShape(9), context->GetInputShape(10), context->GetInputShape(11),
        context->GetInputShape(12), context->GetInputShape(13)};
    const auto hasShape = [](const gert::Shape* shape, std::initializer_list<int64_t> expected) {
        if (shape == nullptr || shape->GetDimNum() != expected.size()) {
            return false;
        }
        size_t dim = 0;
        for (const int64_t value : expected) {
            if (shape->GetDim(dim++) != value) {
                return false;
            }
        }
        return true;
    };
    if (!hasShape(inputs[0], {*mAttr, dsv4_mla_contract::kHidden}) ||
        !hasShape(inputs[1], {dsv4_mla_contract::kHidden, dsv4_mla_contract::kQLora}) ||
        !hasShape(inputs[2], {64, dsv4_mla_contract::kQLora, 2}) ||
        !hasShape(inputs[3], {dsv4_mla_contract::kHidden, dsv4_mla_contract::kHeadDim}) ||
        !hasShape(inputs[4], {64, dsv4_mla_contract::kHeadDim, 2}) ||
        !hasShape(inputs[5], {dsv4_mla_contract::kQLora, qWidth}) || !hasShape(inputs[6], {16, qWidth, 2}) ||
        !hasShape(inputs[7], {dsv4_mla_contract::kQLora}) || !hasShape(inputs[8], {dsv4_mla_contract::kHeadDim}) ||
        !hasShape(inputs[9], {dsv4_mla_contract::kHeadDim}) || !hasShape(inputs[10], {*mAttr, 1, 1, 64}) ||
        !hasShape(inputs[11], {*mAttr, 1, 1, 64}) || !hasShape(inputs[12], {*mAttr}) || inputs[13] == nullptr ||
        inputs[13]->GetDimNum() != 4 || inputs[13]->GetDim(0) <= 0 || inputs[13]->GetDim(1) != 128 ||
        inputs[13]->GetDim(2) != 1 || inputs[13]->GetDim(3) != dsv4_mla_contract::kCacheRowBytes) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* q = context->GetOutputShape(0);
    gert::Shape* qr = context->GetOutputShape(1);
    gert::Shape* qrScale = context->GetOutputShape(2);
    gert::Shape* cache = context->GetOutputShape(3);
    if (q == nullptr || qr == nullptr || qrScale == nullptr || cache == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *q = gert::Shape({*mAttr, qWidth});
    *qr = gert::Shape({*mAttr, 1024});
    // DynamicMxQuant emits one E8M0 scale for every 32 values.  The official
    // pair layout stores two adjacent scales in the final dimension:
    // [tokens, groups / 2, 2] == [4, 16, 2].
    *qrScale = gert::Shape({*mAttr, 16, 2});
    *cache = *inputs[13];
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    context->SetOutputDataType(1, ge::DT_UINT8);
    context->SetOutputDataType(2, ge::DT_UINT8);
    context->SetOutputDataType(3, ge::DT_UINT8);
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(MlaPrologueMxfp8Tp4).InferShape(InferShape).InferDataType(InferDataType);
} // namespace ops
