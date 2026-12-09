// Copyright (c) 2026 Huawei Technologies Co., Ltd.
//
// Torch registration adapter for the existing MLAPrologue MXFP8 ACLNN kernel.
// The public Torch name is TP-agnostic; the underlying CANN symbol keeps its
// registered aclnnMlaPrologueMxfp8Tp4 name and is not renamed here.

#include "acl/acl.h"

#include <array>
#include <cstdint>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include <ATen/ATen.h>
#include <torch/extension.h>

#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"

#include "aclnn_common.h"
#include "torch_npu/csrc/core/npu/NPUGuard.h"

namespace op_api {
namespace {

using TorchResult = std::tuple<at::Tensor, at::Tensor, at::Tensor>;
using torch_npu::NPUStorageImpl;

constexpr int64_t kHidden = 4096;
constexpr int64_t kQLora = 1024;
constexpr int64_t kHeadDim = 512;
constexpr int64_t kGlobalQHeads = 64;
constexpr int64_t kMxGroup = 32;
constexpr int64_t kWeightMxGroup = 64;
constexpr int64_t kMxScalePair = 2;
constexpr int64_t kCacheBlockSize = 128;
constexpr int64_t kCacheHeadNum = 1;
constexpr int64_t kCacheRowBytes = 608;

constexpr int64_t kInputCount = 12;

using InitHugeMem = int (*)(void*, bool);
using UninitHugeMem = void (*)(void*, bool);
using ReleaseHugeMem = void (*)(void*, bool);
using AclCreateTensor = aclTensor* (*)(const int64_t*, uint64_t, aclDataType, const int64_t*, int64_t, aclFormat,
                                       const int64_t*, uint64_t, void*);
using AclDestroyTensor = int (*)(const aclTensor*);

struct TensorSpec {
    const char* name;
    at::ScalarType dtype;
    std::vector<int64_t> shape;
};

void CheckNpuTensor(const at::Tensor& tensor, const TensorSpec& spec, const c10::Device& device)
{
    TORCH_CHECK(tensor.defined(), spec.name, " must be defined");
    TORCH_CHECK(tensor.is_privateuseone(), spec.name, " must be an NPU tensor");
    TORCH_CHECK(tensor.device() == device, spec.name, " must be on ", device, ", got ", tensor.device());
    TORCH_CHECK(tensor.scalar_type() == spec.dtype, spec.name, " has dtype ", tensor.scalar_type(), ", expected ",
                spec.dtype);
    TORCH_CHECK(tensor.sizes().vec() == spec.shape, spec.name, " has shape ", tensor.sizes(), ", expected ",
                spec.shape);
    TORCH_CHECK(tensor.is_contiguous(), spec.name, " must be contiguous");
}

aclFormat GetNpuStorageFormat(const at::Tensor& tensor)
{
    const auto* storageImpl = static_cast<const NPUStorageImpl*>(tensor.storage().unsafeGetStorageImpl());
    TORCH_CHECK(storageImpl != nullptr, "cannot read NPU storage format");
    return storageImpl->npu_desc_.npu_format_;
}

void CheckWeightFormat(const at::Tensor& tensor, const char* name)
{
    const aclFormat format = GetNpuStorageFormat(tensor);
    TORCH_CHECK(format == ACL_FORMAT_FRACTAL_NZ, name, " must use FRACTAL_NZ storage format, got format ",
                static_cast<int>(format));
}

void CheckKvCache(const at::Tensor& tensor, const c10::Device& device)
{
    TORCH_CHECK(tensor.defined(), "kv_cache must be defined");
    TORCH_CHECK(tensor.is_privateuseone(), "kv_cache must be an NPU tensor");
    TORCH_CHECK(tensor.device() == device, "kv_cache must be on ", device, ", got ", tensor.device());
    TORCH_CHECK(tensor.scalar_type() == at::kByte, "kv_cache must have dtype uint8, got ", tensor.scalar_type());
    TORCH_CHECK(tensor.dim() == 4 && tensor.size(0) > 0 && tensor.size(1) == kCacheBlockSize &&
                    tensor.size(2) == kCacheHeadNum && tensor.size(3) == kCacheRowBytes,
                "kv_cache must have shape [block_num, 128, 1, 608], got ", tensor.sizes());
    TORCH_CHECK(tensor.is_contiguous(), "kv_cache must be contiguous");
}

int64_t CheckedQWidth(int64_t m, int64_t tp)
{
    TORCH_CHECK((m == 4 || m == 8) && (tp == 4 || tp == 8), "only M=4/8 and TP=4/8 are supported; got M=", m,
                " TP=", tp);
    return (kGlobalQHeads / tp) * kHeadDim;
}

void ValidateInputs(const at::Tensor& x, const at::Tensor& wqa, const at::Tensor& wqaScale, const at::Tensor& wkv,
                    const at::Tensor& wkvScale, const at::Tensor& wqb, const at::Tensor& wqbScale,
                    const at::Tensor& qGamma, const at::Tensor& qbGamma, const at::Tensor& kvGamma,
                    const at::Tensor& cos, const at::Tensor& sin, const at::Tensor& slotMapping,
                    const at::Tensor& kvCache, int64_t m, int64_t tp)
{
    const int64_t qWidth = CheckedQWidth(m, tp);
    TORCH_CHECK(x.defined() && x.is_privateuseone(), "x must be an NPU tensor");
    const c10::Device device = x.device();

    const std::array<std::pair<const at::Tensor*, TensorSpec>, kInputCount> inputs = {{
        {&x, {"x", at::kBFloat16, {m, kHidden}}},
        {&wqa, {"wqa", at::kByte, {kHidden, kQLora}}},
        {&wqaScale, {"wqa_scale", at::kByte, {kHidden / kWeightMxGroup, kQLora, kMxScalePair}}},
        {&wkv, {"wkv", at::kByte, {kHidden, kHeadDim}}},
        {&wkvScale, {"wkv_scale", at::kByte, {kHidden / kWeightMxGroup, kHeadDim, kMxScalePair}}},
        {&wqb, {"wqb", at::kByte, {kQLora, qWidth}}},
        {&wqbScale, {"wqb_scale", at::kByte, {kQLora / kWeightMxGroup, qWidth, kMxScalePair}}},
        {&qGamma, {"q_gamma", at::kBFloat16, {kQLora}}},
        {&qbGamma, {"qb_gamma", at::kBFloat16, {kHeadDim}}},
        {&kvGamma, {"kv_gamma", at::kBFloat16, {kHeadDim}}},
        {&cos, {"cos", at::kFloat, {m, 1, 1, 64}}},
        {&sin, {"sin", at::kFloat, {m, 1, 1, 64}}},
    }};

    for (const auto& item : inputs) {
        CheckNpuTensor(*item.first, item.second, device);
    }
    CheckWeightFormat(wqa, "wqa");
    CheckWeightFormat(wkv, "wkv");
    CheckWeightFormat(wqb, "wqb");
    TORCH_CHECK(slotMapping.defined(), "slot_mapping must be defined");
    TORCH_CHECK(slotMapping.is_privateuseone(), "slot_mapping must be an NPU tensor");
    TORCH_CHECK(slotMapping.device() == device, "slot_mapping must be on ", device, ", got ", slotMapping.device());
    TORCH_CHECK(slotMapping.scalar_type() == at::kInt, "slot_mapping has dtype ", slotMapping.scalar_type(),
                ", expected Int (int32)");
    TORCH_CHECK(slotMapping.sizes().vec() == std::vector<int64_t>{m}, "slot_mapping has shape ", slotMapping.sizes(),
                ", expected [", m, "]");
    TORCH_CHECK(slotMapping.is_contiguous(), "slot_mapping must be contiguous");
    CheckKvCache(kvCache, device);
}

struct AclTensorState {
    std::vector<aclTensor*> tensors;

    ~AclTensorState()
    {
        Clear();
    }

    void Clear()
    {
        static const auto destroy = reinterpret_cast<AclDestroyTensor>(GetOpApiFuncAddr("aclDestroyTensor"));
        if (destroy != nullptr) {
            for (aclTensor* tensor : tensors) {
                if (tensor != nullptr) {
                    destroy(tensor);
                }
            }
        }
        tensors.clear();
    }

    aclTensor* Add(const at::Tensor& tensor, aclFormat format)
    {
        static const auto create = reinterpret_cast<AclCreateTensor>(GetOpApiFuncAddr("aclCreateTensor"));
        TORCH_CHECK(create != nullptr, "aclCreateTensor is unavailable in the custom op API library");
        const auto shape = tensor.sizes().vec();
        const auto stride = tensor.strides().vec();
        c10::SmallVector<int64_t, 8> storage;
        const auto* storageImpl = static_cast<const NPUStorageImpl*>(tensor.storage().unsafeGetStorageImpl());
        if (storageImpl != nullptr && !storageImpl->npu_desc_.storage_sizes_.empty()) {
            for (const int64_t size : storageImpl->npu_desc_.storage_sizes_) {
                storage.push_back(size);
            }
        } else {
            TORCH_CHECK(tensor.itemsize() > 0, "tensor itemsize must be positive when creating ACL descriptor");
            storage.push_back(static_cast<int64_t>(tensor.storage().nbytes() / tensor.itemsize()));
        }
        const auto dtype = ConvertType(tensor.scalar_type());
        aclTensor* result = create(shape.data(), shape.size(), dtype, stride.data(), tensor.storage_offset(), format,
                                   storage.data(), storage.size(), const_cast<void*>(tensor.storage().data()));
        TORCH_CHECK(result != nullptr, "aclCreateTensor failed for tensor with shape ", tensor.sizes());
        tensors.push_back(result);
        return result;
    }
};

class HugeMemContext {
public:
    HugeMemContext()
    {
        static const auto init = reinterpret_cast<InitHugeMem>(GetOpApiFuncAddr("InitHugeMemThreadLocal"));
        static const auto uninit = reinterpret_cast<UninitHugeMem>(GetOpApiFuncAddr("UnInitHugeMemThreadLocal"));
        static const auto release = reinterpret_cast<ReleaseHugeMem>(GetOpApiFuncAddr("ReleaseHugeMem"));
        init_ = init;
        uninit_ = uninit;
        release_ = release;
        TORCH_CHECK(init_ != nullptr && uninit_ != nullptr && release_ != nullptr,
                    "ACLNN huge-memory lifecycle APIs are unavailable");
        TORCH_CHECK(init_(nullptr, false) == ACL_SUCCESS, "InitHugeMemThreadLocal failed");
        initialized_ = true;
    }

    ~HugeMemContext()
    {
        if (initialized_) {
            Release();
            uninit_(nullptr, false);
        }
    }

    void Release()
    {
        if (!released_) {
            release_(nullptr, false);
            released_ = true;
        }
    }

private:
    InitHugeMem init_ = nullptr;
    UninitHugeMem uninit_ = nullptr;
    ReleaseHugeMem release_ = nullptr;
    bool initialized_ = false;
    bool released_ = false;
};

TorchResult MlaPrologueMxfp8Npu(const at::Tensor& x, const at::Tensor& wqa, const at::Tensor& wqaScale,
                                const at::Tensor& wkv, const at::Tensor& wkvScale, const at::Tensor& wqb,
                                const at::Tensor& wqbScale, const at::Tensor& qGamma, const at::Tensor& qbGamma,
                                const at::Tensor& kvGamma, const at::Tensor& cos, const at::Tensor& sin,
                                const at::Tensor& slotMapping, at::Tensor kvCache, int64_t m, int64_t tp)
{
    ValidateInputs(x, wqa, wqaScale, wkv, wkvScale, wqb, wqbScale, qGamma, qbGamma, kvGamma, cos, sin, slotMapping,
                   kvCache, m, tp);
    const int64_t qWidth = CheckedQWidth(m, tp);
    const c10_npu::OptionalNPUGuard guard(x.device());

    at::Tensor q = at::empty({m, qWidth}, x.options());
    at::Tensor qr = at::empty({m, kQLora}, x.options().dtype(at::kByte));
    at::Tensor qrScale = at::empty({m, kQLora / (kMxGroup * kMxScalePair), kMxScalePair}, x.options().dtype(at::kByte));

    const aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    auto launch = [=]() -> int {
        HugeMemContext hugeMem;
        AclTensorState tensors;
        aclTensor* xAcl = tensors.Add(x, ACL_FORMAT_ND);
        aclTensor* wqaAcl = tensors.Add(wqa, GetNpuStorageFormat(wqa));
        aclTensor* wqaScaleAcl = tensors.Add(wqaScale, ACL_FORMAT_ND);
        aclTensor* wkvAcl = tensors.Add(wkv, GetNpuStorageFormat(wkv));
        aclTensor* wkvScaleAcl = tensors.Add(wkvScale, ACL_FORMAT_ND);
        aclTensor* wqbAcl = tensors.Add(wqb, GetNpuStorageFormat(wqb));
        aclTensor* wqbScaleAcl = tensors.Add(wqbScale, ACL_FORMAT_ND);
        aclTensor* qGammaAcl = tensors.Add(qGamma, ACL_FORMAT_ND);
        aclTensor* qbGammaAcl = tensors.Add(qbGamma, ACL_FORMAT_ND);
        aclTensor* kvGammaAcl = tensors.Add(kvGamma, ACL_FORMAT_ND);
        aclTensor* cosAcl = tensors.Add(cos, ACL_FORMAT_ND);
        aclTensor* sinAcl = tensors.Add(sin, ACL_FORMAT_ND);
        aclTensor* slotMappingAcl = tensors.Add(slotMapping, ACL_FORMAT_ND);
        aclTensor* kvCacheAcl = tensors.Add(kvCache, ACL_FORMAT_ND);
        aclTensor* qAcl = tensors.Add(q, ACL_FORMAT_ND);
        aclTensor* qrAcl = tensors.Add(qr, ACL_FORMAT_ND);
        aclTensor* qrScaleAcl = tensors.Add(qrScale, ACL_FORMAT_ND);
        aclTensor* kvCacheOutAcl = tensors.Add(kvCache, ACL_FORMAT_ND);

        using GetWorkspaceFn =
            int (*)(aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*,
                    aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*, int64_t, int64_t,
                    aclTensor*, aclTensor*, aclTensor*, aclTensor*, uint64_t*, aclOpExecutor**);
        using RunFn = int (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);
        static const auto getWorkspace =
            reinterpret_cast<GetWorkspaceFn>(GetOpApiFuncAddr("aclnnMlaPrologueMxfp8Tp4GetWorkspaceSize"));
        static const auto run = reinterpret_cast<RunFn>(GetOpApiFuncAddr("aclnnMlaPrologueMxfp8Tp4"));
        TORCH_CHECK(getWorkspace != nullptr && run != nullptr,
                    "aclnnMlaPrologueMxfp8Tp4 API is unavailable in the loaded OPP");

        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        const int workspaceStatus =
            getWorkspace(xAcl, wqaAcl, wqaScaleAcl, wkvAcl, wkvScaleAcl, wqbAcl, wqbScaleAcl, qGammaAcl, qbGammaAcl,
                         kvGammaAcl, cosAcl, sinAcl, slotMappingAcl, kvCacheAcl, m, tp, qAcl, qrAcl, qrScaleAcl,
                         kvCacheOutAcl, &workspaceSize, &executor);
        TORCH_CHECK(workspaceStatus == ACL_SUCCESS,
                    "aclnnMlaPrologueMxfp8Tp4GetWorkspaceSize failed: ", workspaceStatus);

        // Allocate on the actual launch stream and in its graph-private pool.
        // NPUWorkspaceAllocator can recycle a captured address across later
        // captures: a replay then overwrites another graph's live outputs.
        // Use the native allocator directly to avoid Python dispatch from
        // inside this OpCommand callback. The caching allocator defers reuse
        // according to stream/capture lifetime; no device synchronize needed.
        std::unique_ptr<void, decltype(&c10_npu::NPUCachingAllocator::raw_delete)> workspace(
            nullptr, &c10_npu::NPUCachingAllocator::raw_delete);
        if (workspaceSize != 0) {
            workspace.reset(c10_npu::NPUCachingAllocator::raw_alloc_with_stream(workspaceSize, stream));
        }
        const int status = run(workspace.get(), workspaceSize, executor, stream);
        // ACLNN's executor and tensor descriptors are backed by the HugeMem
        // context.  Destroy them before releasing that context, as required
        // by the standalone main adapter.
        tensors.Clear();
        hugeMem.Release();
        TORCH_CHECK(status == ACL_SUCCESS, "aclnnMlaPrologueMxfp8Tp4 failed: ", status);
        return status;
    };

    at_npu::native::OpCommand::RunOpApiV2("aclnnMlaPrologueMxfp8Tp4", launch);
    return {q, qr, qrScale};
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("mla_prologue_mxfp8_tp4", &MlaPrologueMxfp8Npu, "MLA Prologue MXFP8");
}
} // namespace op_api
