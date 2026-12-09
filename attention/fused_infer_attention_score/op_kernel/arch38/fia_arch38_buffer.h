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
 * \file fia_arch38_buffer.h
 * \brief同步管理
 */
#ifndef FIA_ARCH38_BUFFER_H
#define FIA_ARCH38_BUFFER_H
#include <type_traits>
#include "../../../common/op_kernel/buffer_mix_core.h"
#include "fia_arch38_static_runtime.h"
#include "lib/matmul_intf.h"
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
using namespace AscendC;
namespace fia_arch38_matmul {
using fa_base_matmul::BufferInfo;
using fa_base_matmul::BufferType;
using fa_base_matmul::SyncType;

// buffer绑定生产者、消费者关系
// L1 buffer的生产者为MTE2或者MTE3，消费者为MTE1
// L0A buffer的生产者为MTE1，消费者为M
// L0B buffer的生产者为MTE1，消费者为M
// L0C buffer的生产者为M，消费者为FIX
template <BufferType bufferType, SyncType syncType = SyncType::INNER_CORE_SYNC>
class Buffer {
    using TensorType = std::conditional_t<bufferType == BufferType::GM, GlobalTensor<uint8_t>, LocalTensor<uint8_t>>;

    template <typename T>
    using TargetTensorType = std::conditional_t<bufferType == BufferType::GM, GlobalTensor<T>, LocalTensor<T>>;

public:
    __aicore__ inline Buffer() {}

    __aicore__ inline void InitTensor(uint32_t offsetBytes, uint32_t sizeBytes, TEventID p2c, TEventID c2p)
    {
        tensor_ = BaseApi::FiaArch38TensorAt<uint8_t>(BufferInfo<bufferType>::Position, offsetBytes, sizeBytes);
        if constexpr (syncType == SyncType::INNER_CORE_SYNC) {
            p2cEventId_ = p2c;
            c2pEventId_ = c2p;
            SetFlag<BufferInfo<bufferType>::EventC2P>(c2pEventId_);
        }
    }

    template <HardEvent EventType>
    __aicore__ inline void Wait()
    {
        if constexpr (syncType == SyncType::INNER_CORE_SYNC) {
            if constexpr (EventType == BufferInfo<bufferType>::EventP2C) {
                WaitFlag<BufferInfo<bufferType>::EventP2C>(p2cEventId_); // 消费者等待生产者完成生产
            } else {
                WaitFlag<BufferInfo<bufferType>::EventC2P>(c2pEventId_); // 生产者等待消费者完成消费
            }
        }
    }

    template <HardEvent EventType>
    __aicore__ inline void Set()
    {
        if constexpr (syncType == SyncType::INNER_CORE_SYNC) {
            if constexpr (EventType == BufferInfo<bufferType>::EventP2C) {
                SetFlag<BufferInfo<bufferType>::EventP2C>(p2cEventId_); // 生产者通知消费者已完成生产
            } else {
                SetFlag<BufferInfo<bufferType>::EventC2P>(c2pEventId_); // 消费者通知生产者已完成消费
            }
        }
    }

    template <HardEvent EventType>
    __aicore__ inline TEventID GetEventID()
    {
        if constexpr (EventType == BufferInfo<bufferType>::EventP2C) {
            return p2cEventId_; // 生产者通知消费者已完成生产
        } else {
            return c2pEventId_; // 消费者通知生产者已完成消费
        }
    }

    template <typename T>
    __aicore__ inline TargetTensorType<T> GetTensor(uint64_t startindex)
    {
        TargetTensorType<T> tmpTensor = tensor_.template ReinterpretCast<T>();
        return tmpTensor[startindex];
    }

    template <typename T>
    __aicore__ inline TargetTensorType<T> GetTensor()
    {
        return tensor_.template ReinterpretCast<T>();
    }

private:
    TensorType tensor_;
    TEventID p2cEventId_ = 0;
    TEventID c2pEventId_ = 0;
};
} // namespace fia_arch38_matmul
#endif
