#include "register/op_impl_registry.h"
#include "../op_kernel/mla_prologue_mxfp8_tp4_contract.h"
#include "../op_kernel/mla_prologue_mxfp8_tp4_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include <cstddef>
#include <cstring>
#include <initializer_list>

namespace optiling {
namespace {
constexpr uint32_t kContractVersion = 0x47303241; // G02A: M4/M8 TP4/TP8
constexpr uint32_t kCacheBlockSize = 128;
constexpr uint32_t kCacheHeadNum = 1;
constexpr uint32_t kCacheDim = dsv4_mla_contract::kCacheRowBytes;

ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t* mAttr = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(0);
    const int64_t* tpAttr = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(1);
    if (mAttr == nullptr || tpAttr == nullptr || *mAttr < 0 || *tpAttr < 0 ||
        !dsv4_mla_contract::Supported(*mAttr, *tpAttr)) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t m = static_cast<uint32_t>(*mAttr);
    const uint32_t tp = static_cast<uint32_t>(*tpAttr);
    const uint32_t qWidth = dsv4_mla_contract::QWidth(tp);
    const gert::StorageShape* const inputs[14] = {
        context->GetInputShape(0),  context->GetInputShape(1), context->GetInputShape(2),  context->GetInputShape(3),
        context->GetInputShape(4),  context->GetInputShape(5), context->GetInputShape(6),  context->GetInputShape(7),
        context->GetInputShape(8),  context->GetInputShape(9), context->GetInputShape(10), context->GetInputShape(11),
        context->GetInputShape(12), context->GetInputShape(13)};
    const auto hasShape = [](const gert::StorageShape* shape, std::initializer_list<int64_t> expected) {
        if (shape == nullptr || shape->GetStorageShape().GetDimNum() != expected.size()) {
            return false;
        }
        const auto& actual = shape->GetStorageShape();
        size_t dim = 0;
        for (const int64_t value : expected) {
            if (actual.GetDim(dim++) != value) {
                return false;
            }
        }
        return true;
    };
    if (!hasShape(inputs[0], {m, dsv4_mla_contract::kHidden}) ||
        !hasShape(inputs[1], {dsv4_mla_contract::kHidden, dsv4_mla_contract::kQLora}) ||
        !hasShape(inputs[2], {64, dsv4_mla_contract::kQLora, 2}) ||
        !hasShape(inputs[3], {dsv4_mla_contract::kHidden, dsv4_mla_contract::kHeadDim}) ||
        !hasShape(inputs[4], {64, dsv4_mla_contract::kHeadDim, 2}) ||
        !hasShape(inputs[5], {dsv4_mla_contract::kQLora, qWidth}) || !hasShape(inputs[6], {16, qWidth, 2}) ||
        !hasShape(inputs[7], {dsv4_mla_contract::kQLora}) || !hasShape(inputs[8], {dsv4_mla_contract::kHeadDim}) ||
        !hasShape(inputs[9], {dsv4_mla_contract::kHeadDim}) || !hasShape(inputs[10], {m, 1, 1, 64}) ||
        !hasShape(inputs[11], {m, 1, 1, 64}) || !hasShape(inputs[12], {m}) || inputs[13] == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& cacheShape = inputs[13]->GetStorageShape();
    if (cacheShape.GetDimNum() != 4 || cacheShape.GetDim(0) <= 0 || cacheShape.GetDim(1) != kCacheBlockSize ||
        cacheShape.GetDim(2) != kCacheHeadNum || cacheShape.GetDim(3) != kCacheDim) {
        return ge::GRAPH_FAILED;
    }

    auto* raw = context->GetRawTilingData();
    if (raw == nullptr || raw->GetData() == nullptr || raw->GetCapacity() < sizeof(dsv4_mla_contract::RawTilingData)) {
        return ge::GRAPH_FAILED;
    }
    const auto layout = dsv4_mla_contract::Workspace(m, tp);
    const dsv4_mla_contract::RawTilingData tiling{
        kContractVersion, m, tp, dsv4_mla_contract::LocalHeads(tp), qWidth, layout.allocatedBytes};
    std::memcpy(raw->GetData(), &tiling, sizeof(tiling));
    raw->SetDataSize(sizeof(tiling));
    context->SetBlockDim(dsv4_mla_contract::LaunchBlocks(m, tp));
    context->SetTilingKey(0);
    // MIX task metadata controls AIC/AIV launch pairing.  Keep the runtime
    // schedule mode at its default; forcing mode 1 invalidates MIX context
    // descriptors on this CANN release.
    size_t* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    workspace[0] = static_cast<size_t>(platform.GetLibApiWorkSpaceSize()) + static_cast<size_t>(layout.allocatedBytes);
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_OPTILING(MlaPrologueMxfp8Tp4).Tiling(TilingFunc);
} // namespace optiling
