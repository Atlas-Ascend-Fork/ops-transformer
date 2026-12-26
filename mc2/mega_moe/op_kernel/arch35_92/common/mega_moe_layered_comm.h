/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_LAYERED_COMM_H
#define MEGA_MOE_LAYERED_COMM_H

#include "mega_moe_hcomm_version.h"

#if defined(ENABLE_MEGA_MOE_LAYERED_KERNEL)
#include "adv_api/hcomm/hcomm.h"
#include "mega_moe_arch_policy.h"
#include "mega_moe_constants.h"
#include "../../../../common/op_kernel/mc2_kernel_context.h"

namespace MegaMoeImpl {

using namespace AscendC;

enum class DispatchWavePhase {
    SUBMIT,
    COMPLETE
};

// 本实现的分块长度小于协议上限；中间分块预留 512B，使后续地址保持原有对齐。
constexpr uint32_t LAYERED_URMA_WRITE_BYTES_LIMIT = 256U * 1024U * 1024U;
#if defined(ENABLE_MEGA_MOE_LAYERED_ROCE_KERNEL)
constexpr uint32_t LAYERED_ROCE_WRITE_BYTES_LIMIT = uint32_t(1) << 31U;
// UBoE 与 URMA 使用相同的写入分块大小。
constexpr uint32_t LAYERED_UBOE_WRITE_BYTES_LIMIT = LAYERED_URMA_WRITE_BYTES_LIMIT;
#endif

// 从当前 Hcomm 的配置类型派生，兼容 9.2 的 URMA 和 9.3 的通用 WQE。
static constexpr auto LAYERED_RELAXED_WQE_WITHOUT_CQE_CONFIG = [] {
    auto config = URMA_DEFAULT_CFG;
    config.odr = 5;
    config.fence = 1;
    config.cqe = 0;
    return config;
}();

static constexpr auto LAYERED_STRONG_CQE_WQE_CONFIG = [] {
    auto config = LAYERED_RELAXED_WQE_WITHOUT_CQE_CONFIG;
    config.odr = 6;
    config.cqe = 1;
    return config;
}();

// 仅关闭完成上报，其余配置跟随底层默认值。
static constexpr auto LAYERED_URMA_WRITE_WITHOUT_CQE_CONFIG = [] {
    auto config = URMA_DEFAULT_CFG;
    config.cqe = 0;
    return config;
}();
#if defined(ENABLE_MEGA_MOE_LAYERED_ROCE_KERNEL)
static constexpr auto LAYERED_ROCE_WITHOUT_CQE_CONFIG = [] {
    auto config = ROCE_DEFAULT_CFG;
    config.cqe = 0;
    return config;
}();
#endif

// Arch35 按对端统计已发 WQE，周期性生成 CQE 供 Drain 回收；Arch92 逐次上报完成。
class LayeredPeriodicCqePolicy {
public:
    template <auto const& WithoutCqe, typename Backend, typename Handle>
    __aicore__ inline int32_t WriteNbi(uint32_t peer, Backend& backend, Handle& batch, GM_ADDR dst, GM_ADDR src,
                                       uint32_t bytes)
    {
        if (ShouldGenerateCqe(peer)) {
            return backend.WriteNbi(batch, dst, src, bytes);
        }
        return backend.template WriteNbi<WithoutCqe>(batch, dst, src, bytes);
    }

    // Server Combine 仅向本 URMA 域内的对端发送通知。
    template <typename Backend, typename Handle>
    __aicore__ inline int32_t WriteWithNotifyNbi(uint32_t peer, Backend& backend, Handle& batch, GM_ADDR dst,
                                                 GM_ADDR src, uint32_t bytes, GM_ADDR notifyAddr, uint64_t notifyValue)
    {
        if (ShouldGenerateCqe(peer)) {
            return backend.WriteWithNotifyNbi(batch, dst, src, bytes, notifyAddr, notifyValue);
        }
        return backend.template WriteWithNotifyNbi<LAYERED_URMA_WRITE_WITHOUT_CQE_CONFIG>(batch, dst, src, bytes,
                                                                                          notifyAddr, notifyValue);
    }

private:
    __aicore__ inline bool ShouldGenerateCqe(uint32_t peer)
    {
#if defined(MEGA_MOE_ARCH35_DEVICE)
        // 跨批次累计请求；切换通道时首个写请求生成 CQE。
        if (peer != lastPeer_) {
            const bool switching = lastPeer_ != UINT32_MAX;
            lastPeer_ = peer;
            requestCount_ = 0U;
            if (switching) {
                return true;
            }
        }
        if (++requestCount_ == 256U) {
            requestCount_ = 0U;
            return true;
        }
        return false;
#else
        return true; // Arch92 使用原有 Drain 协议，每次写入均上报完成。
#endif
    }

#if defined(MEGA_MOE_ARCH35_DEVICE)
    uint32_t lastPeer_ = UINT32_MAX;
    uint32_t requestCount_ = 0U;
#endif
};

struct TransferRegion {
    GM_ADDR dst;
    GM_ADDR src;
    uint64_t bytes;
};

struct TransferBatchLimits {
    uint32_t byteLimit;
    uint32_t wqeCapacity;
};

// 兼容单笔长度严格小于上限的协议，中间块保持 512B 对齐。
template <typename Transfer>
__aicore__ inline void ForEachTransferChunk(TransferRegion region, uint32_t limit, Transfer transfer)
{
    while (region.bytes != 0U) {
        const uint32_t bytes = static_cast<uint32_t>(region.bytes < limit ? region.bytes : limit - ALIGN_512);
        transfer(region.dst, region.src, bytes);
        region.dst += bytes;
        region.src += bytes;
        region.bytes -= bytes;
    }
}

// 满批立即提交，尾批可以继续追加同一对端的下一段数据。
template <typename Comm, typename Transfer>
__aicore__ inline void AppendBatchTransfer(Comm& comm, typename Comm::BatchHandle& batch, TransferRegion region,
                                           uint32_t& pending, Transfer transfer)
{
    const auto limits = comm.GetTransferBatchLimits(batch);
    ForEachTransferChunk(
        region, limits.byteLimit, [&](GM_ADDR dst, GM_ADDR src, uint32_t bytes) __attribute__((cce_aicore)) {
            transfer(dst, src, bytes);
            if (++pending == limits.wqeCapacity) {
                comm.BatchCommit(batch);
                pending = 0U;
            }
        });
}

namespace CombineImpl {

template <typename CommPolicy>
struct LayeredCombineBatchState {
    // 实际接收卡：普通模式为 token 原始输入卡，Server 去重模式为本 Server 中继卡。
    uint32_t dstRankId = 0U;
    typename CommPolicy::BatchHandle batchHandle{};
    uint32_t pendingTokenCount = 0U;
    bool hasRows = false; // 当前 peer 在本 wave 已有有效行，批次提交后仍保留。

    __aicore__ inline void CountTokenAndCommitIfFull(CommPolicy& comm)
    {
        constexpr uint32_t BATCH_TOKENS = 256U;
        if (++pendingTokenCount == BATCH_TOKENS) {
            comm.BatchCommit(batchHandle);
            pendingTokenCount = 0U;
        }
    }
};

} // namespace CombineImpl

// 封装 Layered 路径使用的 URMA 通信接口。
class LayeredUrmaComm {
public:
    using Channel = AscendC::ChannelHandle;
    using BatchHandle = AscendC::BatchHandle<AscendC::ChannelHandle>;

    __aicore__ inline explicit LayeredUrmaComm(__gm__ Mc2Aclnn::Mc2MoeContext* context)
        : context_(context),
          rankId_(context->epRankId)
    {}

    __aicore__ inline ChannelHandle GetChannel(uint32_t peer) const
    {
        const uint32_t index = peer > rankId_ ? peer - 1U : peer;
        return context_->hcommHandle_[index];
    }

    __aicore__ inline int32_t Init(const LocalTensor<uint8_t>& scratch, uint32_t bytes)
    {
        return hcomm_.Init(scratch, bytes);
    }

    __aicore__ inline int32_t Lock(ChannelHandle channel)
    {
        return hcomm_.Lock(channel);
    }
    __aicore__ inline int32_t Unlock(ChannelHandle channel)
    {
        return hcomm_.Unlock(channel);
    }

    /*
     * 绑定本核固定的批量描述符工作区；与 Init 使用的通信临时区相互独立。
     */
    __aicore__ inline void BindBatchBuffer(const LocalTensor<uint8_t>& buffer, uint32_t bytes)
    {
        batchBuffer_ = buffer;
        batchBufferBytes_ = bytes;
    }

    /*
     * 复用已绑定的 UB 工作区，为目标通道及远端注册内存新建批量句柄。
     */
    __aicore__ inline BatchHandle MakeBatchHandle(ChannelHandle channel, GM_ADDR remoteAddr)
    {
        return hcomm_.MakeBatchHandle(channel, batchBuffer_, batchBufferBytes_, remoteAddr);
    }

    // 使用 Hcomm 默认写配置，生成 CQE。
    __aicore__ inline int32_t WriteNbi(ChannelHandle channel, GM_ADDR dst, GM_ADDR src, uint64_t bytes)
    {
        return hcomm_.WriteNbi(channel, dst, src, bytes);
    }

    // 自动拆分超长连续写，不等待完成；完成依赖仍由调用方通过 Drain 建立。
    __aicore__ inline void WriteNbiChunked(Channel channel, GM_ADDR dst, GM_ADDR src, uint64_t bytes)
    {
        ForEachTransferChunk(
            {dst, src, bytes},
            LAYERED_URMA_WRITE_BYTES_LIMIT, [&](GM_ADDR to, GM_ADDR from, uint32_t chunk) __attribute__((cce_aicore)) {
                WriteNbi(channel, to, from, chunk);
            });
    }

    __aicore__ inline TransferBatchLimits GetTransferBatchLimits(const BatchHandle&) const
    {
        return {LAYERED_URMA_WRITE_BYTES_LIMIT, batchBufferBytes_ / HCOMM_BATCH_WQE_BYTES};
    }

    __aicore__ inline int32_t WriteNbi(BatchHandle& batch, GM_ADDR dst, GM_ADDR src, uint32_t bytes)
    {
        return hcomm_.WriteNbi(batch, dst, src, bytes);
    }

    __aicore__ inline int32_t WriteNbiWithPeriodicCqe(uint32_t peer, BatchHandle& b, GM_ADDR dst, GM_ADDR src,
                                                      uint32_t bytes)
    {
        return completion_.WriteNbi<LAYERED_URMA_WRITE_WITHOUT_CQE_CONFIG>(peer, hcomm_, b, dst, src, bytes);
    }

    __aicore__ inline int32_t WriteWithNotifyNbiWithPeriodicCqe(uint32_t peer, BatchHandle& b, GM_ADDR dst, GM_ADDR src,
                                                                uint32_t bytes, GM_ADDR notifyAddr,
                                                                uint64_t notifyValue)
    {
        return completion_.WriteWithNotifyNbi(peer, hcomm_, b, dst, src, bytes, notifyAddr, notifyValue);
    }

    __aicore__ inline int32_t ReadNbi(ChannelHandle channel, GM_ADDR dst, GM_ADDR src, uint64_t bytes)
    {
        return hcomm_.ReadNbi(channel, dst, src, bytes);
    }

    __aicore__ inline int32_t ReadNbi(BatchHandle& batch, GM_ADDR dst, GM_ADDR src, uint32_t bytes)
    {
        return hcomm_.ReadNbi(batch, dst, src, bytes);
    }

    __aicore__ inline int32_t ReadRelaxedNbi(BatchHandle& batch, GM_ADDR dst, GM_ADDR src, uint32_t bytes)
    {
        return hcomm_.ReadNbi<LAYERED_RELAXED_WQE_WITHOUT_CQE_CONFIG>(batch, dst, src, bytes);
    }

    __aicore__ inline int32_t ReadStrongNbiWithCqe(BatchHandle& batch, GM_ADDR dst, GM_ADDR src, uint32_t bytes)
    {
        return hcomm_.ReadNbi<LAYERED_STRONG_CQE_WQE_CONFIG>(batch, dst, src, bytes);
    }

    // 弱执行保序写（ODR=5），配置完成保序，不生成 CQE。
    __aicore__ inline int32_t WriteRelaxedNbi(BatchHandle& batch, GM_ADDR dst, GM_ADDR src, uint32_t bytes)
    {
        return hcomm_.WriteNbi<LAYERED_RELAXED_WQE_WITHOUT_CQE_CONFIG>(batch, dst, src, bytes);
    }

    /*
     * 整批发送的尾通知同时生成 CQE；若全部写入均为 cqe=0，
     * Drain 无法确认这些写入已全部完成。
     */
    __aicore__ inline int32_t WriteStrongNbiWithCqe(BatchHandle& batch, GM_ADDR dst, GM_ADDR src, uint32_t bytes)
    {
        return hcomm_.WriteNbi<LAYERED_STRONG_CQE_WQE_CONFIG>(batch, dst, src, bytes);
    }

    __aicore__ inline int32_t BatchCommit(BatchHandle& batch)
    {
        return hcomm_.BatchCommit(batch);
    }
    __aicore__ inline int32_t Drain(BatchHandle& batch)
    {
        return hcomm_.Drain(batch);
    }
    __aicore__ inline int32_t Drain(ChannelHandle channel)
    {
        return hcomm_.Drain(channel);
    }

private:
    LayeredPeriodicCqePolicy completion_;
    __gm__ Mc2Aclnn::Mc2MoeContext* const context_;
    const uint32_t rankId_;
    LocalTensor<uint8_t> batchBuffer_;
    uint32_t batchBufferBytes_ = 0U;
    Hcomm<COMM_PROTOCOL_UB_CTP> hcomm_;
};

#if defined(ENABLE_MEGA_MOE_LAYERED_ROCE_KERNEL)
// The communication library owns SQ/CQ reclamation for consecutive commits.
// Explicit completion waits follow the existing business dependencies.
// The scheduling/peermem layout remains the real Layered path.
class LayeredUbxComm {
public:
    struct Channel {
        ChannelHandle native{};
        bool roce = false;
    };
    struct BatchHandle {
        AscendC::BatchHandle<ChannelHandle> native{};
        bool roce = false;
    };
    __aicore__ inline LayeredUbxComm(__gm__ Mc2Aclnn::Mc2MoeContext* context)
        : ctx_(context),
          rank_(context->epRankId),
          rankNumPerServer_(context->rankSizePerServer),
          serverId_(rank_ / rankNumPerServer_)
    {}
    __aicore__ inline int32_t Init(const LocalTensor<uint8_t>& scratch, uint32_t bytes)
    {
        const int32_t urmaRet = urma_.Init(scratch, bytes);
        const int32_t roceRet = roce_.Init(scratch, bytes);
        return urmaRet != HCOMM_SUCCESS ? urmaRet : roceRet;
    }
    __aicore__ inline Channel GetChannel(uint32_t peer) const
    {
        // Retain peer routing with the native handle; later calls need no reverse lookup.
        return {ctx_->hcommHandle_[peer > rank_ ? peer - 1 : peer], peer / rankNumPerServer_ != serverId_};
    }
    __aicore__ inline int32_t Lock(Channel ch)
    {
        return ch.roce ? roce_.Lock(ch.native) : urma_.Lock(ch.native);
    }
    __aicore__ inline int32_t Unlock(Channel ch)
    {
        return ch.roce ? roce_.Unlock(ch.native) : urma_.Unlock(ch.native);
    }
    /*
     * 两种协议共用本核固定的批量描述符工作区，不改变各自的 Init 临时区。
     */
    __aicore__ inline void BindBatchBuffer(const LocalTensor<uint8_t>& buffer, uint32_t bytes)
    {
        batchBuffer_ = buffer;
        batchBufferBytes_ = bytes;
    }

    /*
     * 为目标通道新建批量句柄，并保持 RoCE 所需的本端注册内存选择。
     */
    __aicore__ inline BatchHandle MakeBatchHandle(Channel ch, GM_ADDR remote)
    {
        BatchHandle b{};
        b.roce = ch.roce;
        GM_ADDR local = reinterpret_cast<GM_ADDR>(ctx_->epHcclBuffer_[rank_]);
        b.native = b.roce ? roce_.MakeBatchHandle(ch.native, batchBuffer_, batchBufferBytes_, remote, local) :
                            urma_.MakeBatchHandle(ch.native, batchBuffer_, batchBufferBytes_, remote);
        return b;
    }
    __aicore__ inline int32_t WriteNbi(Channel ch, GM_ADDR dst, GM_ADDR src, uint64_t bytes)
    {
        return ch.roce ? roce_.WriteNbi(ch.native, dst, src, bytes) : urma_.WriteNbi(ch.native, dst, src, bytes);
    }
    // 自动拆分超长连续写，不等待完成；完成依赖仍由调用方通过 Drain 建立。
    __aicore__ inline void WriteNbiChunked(Channel channel, GM_ADDR dst, GM_ADDR src, uint64_t bytes)
    {
        ForEachTransferChunk(
            {dst, src, bytes}, channel.roce ? LAYERED_ROCE_WRITE_BYTES_LIMIT : LAYERED_URMA_WRITE_BYTES_LIMIT,
            [&](GM_ADDR to, GM_ADDR from, uint32_t chunk)
                __attribute__((cce_aicore)) { WriteNbi(channel, to, from, chunk); });
    }

    __aicore__ inline TransferBatchLimits GetTransferBatchLimits(const BatchHandle& batch) const
    {
        return {batch.roce ? LAYERED_ROCE_WRITE_BYTES_LIMIT : LAYERED_URMA_WRITE_BYTES_LIMIT,
                batchBufferBytes_ / HCOMM_BATCH_WQE_BYTES};
    }

    __aicore__ inline int32_t WriteNbi(BatchHandle& b, GM_ADDR dst, GM_ADDR src, uint32_t bytes)
    {
        return b.roce ? roce_.WriteNbi(b.native, dst, src, bytes) : urma_.WriteNbi(b.native, dst, src, bytes);
    }
    // 普通 Combine 直接写回输入卡，包括其他 UB 域中的卡。
    __aicore__ inline int32_t WriteNbiWithPeriodicCqe(uint32_t peer, BatchHandle& b, GM_ADDR dst, GM_ADDR src,
                                                      uint32_t bytes)
    {
        return b.roce ?
                   completion_.WriteNbi<LAYERED_ROCE_WITHOUT_CQE_CONFIG>(peer, roce_, b.native, dst, src, bytes) :
                   completion_.WriteNbi<LAYERED_URMA_WRITE_WITHOUT_CQE_CONFIG>(peer, urma_, b.native, dst, src, bytes);
    }

    __aicore__ inline int32_t WriteWithNotifyNbiWithPeriodicCqe(uint32_t peer, BatchHandle& b, GM_ADDR dst, GM_ADDR src,
                                                                uint32_t bytes, GM_ADDR notifyAddr,
                                                                uint64_t notifyValue)
    {
        return completion_.WriteWithNotifyNbi(peer, urma_, b.native, dst, src, bytes, notifyAddr, notifyValue);
    }
    __aicore__ inline int32_t WriteRelaxedNbi(BatchHandle& b, GM_ADDR dst, GM_ADDR src, uint32_t bytes)
    {
        return b.roce ? roce_.WriteNbi(b.native, dst, src, bytes) :
                        urma_.WriteNbi<LAYERED_RELAXED_WQE_WITHOUT_CQE_CONFIG>(b.native, dst, src, bytes);
    }
    __aicore__ inline int32_t WriteStrongNbiWithCqe(BatchHandle& b, GM_ADDR dst, GM_ADDR src, uint32_t bytes)
    {
        // RoCE 由同一 QP 的发送队列保序，URMA 使用强保序写，尾通知生成 CQE。
        return b.roce ? roce_.WriteNbi(b.native, dst, src, bytes) :
                        urma_.WriteNbi<LAYERED_STRONG_CQE_WQE_CONFIG>(b.native, dst, src, bytes);
    }
    __aicore__ inline int32_t ReadNbi(Channel ch, GM_ADDR dst, GM_ADDR src, uint64_t bytes)
    {
        return ch.roce ? roce_.ReadNbi(ch.native, dst, src, bytes) : urma_.ReadNbi(ch.native, dst, src, bytes);
    }
    __aicore__ inline int32_t ReadNbi(BatchHandle& b, GM_ADDR dst, GM_ADDR src, uint32_t bytes)
    {
        return b.roce ? roce_.ReadNbi(b.native, dst, src, bytes) : urma_.ReadNbi(b.native, dst, src, bytes);
    }

    __aicore__ inline int32_t ReadRelaxedNbi(BatchHandle& b, GM_ADDR dst, GM_ADDR src, uint32_t bytes)
    {
        // RoCE 保留本协议的 fence，仅批尾读生成 CQE。
        return b.roce ? roce_.ReadNbi<LAYERED_ROCE_WITHOUT_CQE_CONFIG>(b.native, dst, src, bytes) :
                        urma_.ReadNbi<LAYERED_RELAXED_WQE_WITHOUT_CQE_CONFIG>(b.native, dst, src, bytes);
    }
    __aicore__ inline int32_t ReadStrongNbiWithCqe(BatchHandle& b, GM_ADDR dst, GM_ADDR src, uint32_t bytes)
    {
        return b.roce ? roce_.ReadNbi<ROCE_DEFAULT_CFG>(b.native, dst, src, bytes) :
                        urma_.ReadNbi<LAYERED_STRONG_CQE_WQE_CONFIG>(b.native, dst, src, bytes);
    }
    __aicore__ inline int32_t BatchCommit(BatchHandle& b)
    {
        return b.roce ? roce_.BatchCommit(b.native) : urma_.BatchCommit(b.native);
    }
    __aicore__ inline int32_t Drain(BatchHandle& b)
    {
        return b.roce ? roce_.Drain(b.native) : urma_.Drain(b.native);
    }

    __aicore__ inline int32_t Drain(Channel ch)
    {
        return ch.roce ? roce_.Drain(ch.native) : urma_.Drain(ch.native);
    }

private:
    LayeredPeriodicCqePolicy completion_;
    __gm__ Mc2Aclnn::Mc2MoeContext* ctx_;
    uint32_t rank_;
    const uint32_t rankNumPerServer_;
    const uint32_t serverId_;
    LocalTensor<uint8_t> batchBuffer_;
    uint32_t batchBufferBytes_ = 0U;
    Hcomm<COMM_PROTOCOL_UB_CTP> urma_;
    Hcomm<COMM_PROTOCOL_ROCE> roce_;
};

// UB 域内使用 URMA（UB_CTP），跨 UB 域使用 AIV 直驱 UBoE。
class LayeredUboeComm {
public:
    struct Channel {
        ChannelHandle native{};
        bool uboe = false;
    };
    struct BatchHandle {
        AscendC::BatchHandle<ChannelHandle> native{};
        bool uboe = false;
    };
    __aicore__ inline LayeredUboeComm(__gm__ Mc2Aclnn::Mc2MoeContext* context)
        : ctx_(context),
          rank_(context->epRankId),
          rankNumPerServer_(context->rankSizePerServer),
          serverId_(rank_ / rankNumPerServer_)
    {}
    __aicore__ inline int32_t Init(const LocalTensor<uint8_t>& scratch, uint32_t bytes)
    {
        const int32_t urmaRet = urma_.Init(scratch, bytes);
        const int32_t uboeRet = uboe_.Init(scratch, bytes);
        return urmaRet != HCOMM_SUCCESS ? urmaRet : uboeRet;
    }
    __aicore__ inline Channel GetChannel(uint32_t peer) const
    {
        // 保存 peer 所属域，后续调用据此选择通信协议。
        return {ctx_->hcommHandle_[peer > rank_ ? peer - 1 : peer], peer / rankNumPerServer_ != serverId_};
    }
    __aicore__ inline int32_t Lock(Channel ch)
    {
        return ch.uboe ? uboe_.Lock(ch.native) : urma_.Lock(ch.native);
    }
    __aicore__ inline int32_t Unlock(Channel ch)
    {
        return ch.uboe ? uboe_.Unlock(ch.native) : urma_.Unlock(ch.native);
    }
    /*
     * 两种协议共用本核固定的批量描述符工作区，不改变各自的 Init 临时区。
     */
    __aicore__ inline void BindBatchBuffer(const LocalTensor<uint8_t>& buffer, uint32_t bytes)
    {
        batchBuffer_ = buffer;
        batchBufferBytes_ = bytes;
    }

    /*
     * 为目标通道及远端注册内存新建批量句柄。
     */
    __aicore__ inline BatchHandle MakeBatchHandle(Channel ch, GM_ADDR remote)
    {
        BatchHandle b{};
        b.uboe = ch.uboe;
        // 批量句柄只需指定远端注册内存。
        b.native = b.uboe ? uboe_.MakeBatchHandle(ch.native, batchBuffer_, batchBufferBytes_, remote) :
                            urma_.MakeBatchHandle(ch.native, batchBuffer_, batchBufferBytes_, remote);
        return b;
    }
    __aicore__ inline int32_t WriteNbi(Channel ch, GM_ADDR dst, GM_ADDR src, uint64_t bytes)
    {
        return ch.uboe ? uboe_.WriteNbi(ch.native, dst, src, bytes) : urma_.WriteNbi(ch.native, dst, src, bytes);
    }
    // 自动拆分超长连续写，不等待完成；完成依赖仍由调用方通过 Drain 建立。
    __aicore__ inline void WriteNbiChunked(Channel channel, GM_ADDR dst, GM_ADDR src, uint64_t bytes)
    {
        ForEachTransferChunk(
            {dst, src, bytes}, channel.uboe ? LAYERED_UBOE_WRITE_BYTES_LIMIT : LAYERED_URMA_WRITE_BYTES_LIMIT,
            [&](GM_ADDR to, GM_ADDR from, uint32_t chunk)
                __attribute__((cce_aicore)) { WriteNbi(channel, to, from, chunk); });
    }

    __aicore__ inline TransferBatchLimits GetTransferBatchLimits(const BatchHandle& batch) const
    {
        return {batch.uboe ? LAYERED_UBOE_WRITE_BYTES_LIMIT : LAYERED_URMA_WRITE_BYTES_LIMIT,
                batchBufferBytes_ / HCOMM_BATCH_WQE_BYTES};
    }

    __aicore__ inline int32_t WriteNbi(BatchHandle& b, GM_ADDR dst, GM_ADDR src, uint32_t bytes)
    {
        return b.uboe ? uboe_.WriteNbi(b.native, dst, src, bytes) : urma_.WriteNbi(b.native, dst, src, bytes);
    }
    // Server combine 归并只向域内 peer 写入。
    __aicore__ inline int32_t WriteNbiWithPeriodicCqe(uint32_t peer, BatchHandle& b, GM_ADDR dst, GM_ADDR src,
                                                      uint32_t bytes)
    {
        return b.uboe ?
                   completion_.WriteNbi<LAYERED_URMA_WRITE_WITHOUT_CQE_CONFIG>(peer, uboe_, b.native, dst, src, bytes) :
                   completion_.WriteNbi<LAYERED_URMA_WRITE_WITHOUT_CQE_CONFIG>(peer, urma_, b.native, dst, src, bytes);
    }

    __aicore__ inline int32_t WriteWithNotifyNbiWithPeriodicCqe(uint32_t peer, BatchHandle& b, GM_ADDR dst, GM_ADDR src,
                                                                uint32_t bytes, GM_ADDR notifyAddr,
                                                                uint64_t notifyValue)
    {
        return completion_.WriteWithNotifyNbi(peer, urma_, b.native, dst, src, bytes, notifyAddr, notifyValue);
    }
    __aicore__ inline int32_t WriteRelaxedNbi(BatchHandle& b, GM_ADDR dst, GM_ADDR src, uint32_t bytes)
    {
        return b.uboe ? uboe_.WriteNbi<LAYERED_RELAXED_WQE_WITHOUT_CQE_CONFIG>(b.native, dst, src, bytes) :
                        urma_.WriteNbi<LAYERED_RELAXED_WQE_WITHOUT_CQE_CONFIG>(b.native, dst, src, bytes);
    }
    __aicore__ inline int32_t WriteStrongNbiWithCqe(BatchHandle& b, GM_ADDR dst, GM_ADDR src, uint32_t bytes)
    {
        // 尾写使用强保序并生成 CQE，供 Drain 等待此前的写入完成。
        return b.uboe ? uboe_.WriteNbi<LAYERED_STRONG_CQE_WQE_CONFIG>(b.native, dst, src, bytes) :
                        urma_.WriteNbi<LAYERED_STRONG_CQE_WQE_CONFIG>(b.native, dst, src, bytes);
    }
    __aicore__ inline int32_t ReadNbi(Channel ch, GM_ADDR dst, GM_ADDR src, uint64_t bytes)
    {
        return ch.uboe ? uboe_.ReadNbi(ch.native, dst, src, bytes) : urma_.ReadNbi(ch.native, dst, src, bytes);
    }
    __aicore__ inline int32_t ReadNbi(BatchHandle& b, GM_ADDR dst, GM_ADDR src, uint32_t bytes)
    {
        return b.uboe ? uboe_.ReadNbi(b.native, dst, src, bytes) : urma_.ReadNbi(b.native, dst, src, bytes);
    }

    __aicore__ inline int32_t ReadRelaxedNbi(BatchHandle& b, GM_ADDR dst, GM_ADDR src, uint32_t bytes)
    {
        return b.uboe ? uboe_.ReadNbi<LAYERED_RELAXED_WQE_WITHOUT_CQE_CONFIG>(b.native, dst, src, bytes) :
                        urma_.ReadNbi<LAYERED_RELAXED_WQE_WITHOUT_CQE_CONFIG>(b.native, dst, src, bytes);
    }
    __aicore__ inline int32_t ReadStrongNbiWithCqe(BatchHandle& b, GM_ADDR dst, GM_ADDR src, uint32_t bytes)
    {
        return b.uboe ? uboe_.ReadNbi<LAYERED_STRONG_CQE_WQE_CONFIG>(b.native, dst, src, bytes) :
                        urma_.ReadNbi<LAYERED_STRONG_CQE_WQE_CONFIG>(b.native, dst, src, bytes);
    }
    __aicore__ inline int32_t BatchCommit(BatchHandle& b)
    {
        return b.uboe ? uboe_.BatchCommit(b.native) : urma_.BatchCommit(b.native);
    }
    __aicore__ inline int32_t Drain(BatchHandle& b)
    {
        return b.uboe ? uboe_.Drain(b.native) : urma_.Drain(b.native);
    }

    __aicore__ inline int32_t Drain(Channel ch)
    {
        return ch.uboe ? uboe_.Drain(ch.native) : urma_.Drain(ch.native);
    }

private:
    LayeredPeriodicCqePolicy completion_;
    __gm__ Mc2Aclnn::Mc2MoeContext* ctx_;
    uint32_t rank_;
    const uint32_t rankNumPerServer_;
    const uint32_t serverId_;
    LocalTensor<uint8_t> batchBuffer_;
    uint32_t batchBufferBytes_ = 0U;
    Hcomm<COMM_PROTOCOL_UB_CTP> urma_;
    Hcomm<COMM_PROTOCOL_UBOE> uboe_;
};

#endif // ENABLE_MEGA_MOE_LAYERED_ROCE_KERNEL

} // namespace MegaMoeImpl
#endif
#endif
