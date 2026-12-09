/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fia_arch38_buffers_policy.h
 * \brief 综合管理buffer的内存和同步
 */
#ifndef FIA_ARCH38_BUFFERS_POLICY_H
#define FIA_ARCH38_BUFFERS_POLICY_H

#include "fia_arch38_buffer.h"
#define NUM_2 2
#define NUM_3 3
#define NUM_4 4
// Q复用 KV复用
// 申请单块buffer
namespace fia_arch38_matmul {
template <BufferType bufferType, SyncType syncType = SyncType::INNER_CORE_SYNC>
class BuffersPolicySingleBuffer {
public:
    __aicore__ inline void InitAt(uint32_t offsetBytes, uint32_t slotBytes, TEventID p2cBase = 0, TEventID c2pBase = 0)
    {
        buffer_.InitTensor(offsetBytes, slotBytes, p2cBase, c2pBase);
    }

    __aicore__ inline Buffer<bufferType, syncType>& Get()
    {
        return buffer_;
    }

    __aicore__ inline Buffer<bufferType, syncType>& GetPre()
    {
        return Get();
    }

    __aicore__ inline Buffer<bufferType, syncType>& GetReused()
    {
        return Get();
    }

private:
    Buffer<bufferType, syncType> buffer_;
};

// 申请2个buffer，乒乓轮转
template <BufferType bufferType, SyncType syncType = SyncType::INNER_CORE_SYNC>
class BuffersPolicyDB {
public:
    __aicore__ inline void InitAt(uint32_t offsetBytes, uint32_t slotBytes, TEventID p2cBase = 0, TEventID c2pBase = 0)
    {
        ping_.InitTensor(offsetBytes, slotBytes, p2cBase, c2pBase);
        pong_.InitTensor(offsetBytes + slotBytes, slotBytes, p2cBase + 1, c2pBase + 1);
    }

    __aicore__ inline Buffer<bufferType, syncType>& Get()
    {
        if (flag1_) { // 1
            flag1_ = 0;
            return ping_;
        } else { // 0
            flag1_ = 1;
            return pong_;
        }
    }

    // 需要与Get联用， 首次调用Get，第二次调用GetPre(Q复用)
    __aicore__ inline Buffer<bufferType, syncType>& GetPre()
    {
        if (flag1_) { // 0->1
            return pong_;
        } else { // 1->0
            return ping_;
        }
    }

    // 需要与Get,GetPre联用， 首次调用Get，第二次调用GetPre,第三次复用时GetReused(KV复用)
    __aicore__ inline Buffer<bufferType, syncType>& GetReused()
    {
        if (flag2_ == 0) {
            flag2_ = 1;
            return pong_;
        } else {
            flag2_ = 0;
            return ping_;
        }
    }

    __aicore__ inline Buffer<bufferType, syncType>& GetReused(bool isNextS2IdxNoChange)
    {
        if (isNextS2IdxNoChange) {
            if (flag2_ == 0) {
                return pong_;
            } else {
                return ping_;
            }
        } else {
            return GetReused();
        }
    }

private:
    Buffer<bufferType, syncType> ping_;
    Buffer<bufferType, syncType> pong_;
    uint32_t flag1_ = 0;
    uint32_t flag2_ = 0;
};

// 申请3个buffer, 轮转
template <BufferType bufferType, SyncType syncType = SyncType::INNER_CORE_SYNC>
class BuffersPolicy3buff {
public:
    __aicore__ inline void InitAt(uint32_t offsetBytes, uint32_t slotBytes, TEventID p2cBase = 0, TEventID c2pBase = 0)
    {
        a_.InitTensor(offsetBytes, slotBytes, p2cBase, c2pBase);
        b_.InitTensor(offsetBytes + slotBytes, slotBytes, p2cBase + 1, c2pBase + 1);
        c_.InitTensor(offsetBytes + 2 * slotBytes, slotBytes, p2cBase + 2, c2pBase + 2);
    }

    __aicore__ inline Buffer<bufferType, syncType>& Get()
    {
        if (flag1_ == 0) {
            flag1_ = 1;
            return a_;
        } else if (flag1_ == 1) {
            flag1_ = NUM_2;
            return b_;
        } else {
            flag1_ = 0;
            return c_;
        }
    }

    __aicore__ inline Buffer<bufferType, syncType>& GetVec()
    { // 混合核架构
        if (flag1_vec1_ == 0) {
            flag1_vec1_ = 1;
            return a_;
        } else if (flag1_vec1_ == 1) {
            flag1_vec1_ = NUM_2;
            return b_;
        } else {
            flag1_vec1_ = 0;
            return c_;
        }
    }

    __aicore__ inline Buffer<bufferType, syncType>& GetCube()
    { // 混合核架构
        if (flag1_bmm2_ == 0) {
            flag1_bmm2_ = 1;
            return a_;
        } else if (flag1_bmm2_ == 1) {
            flag1_bmm2_ = NUM_2;
            return b_;
        } else {
            flag1_bmm2_ = 0;
            return c_;
        }
    }

    // Q复用
    __aicore__ inline Buffer<bufferType, syncType>& GetPre()
    {
        if (flag1_ == 0) {
            return c_;
        } else if (flag1_ == 1) {
            return a_;
        } else {
            return b_;
        }
    }

    // KV复用
    __aicore__ inline Buffer<bufferType, syncType>& GetReused()
    {
        if (flag2_ == 0) {
            flag2_ = 1;
            return a_;
        } else if (flag2_ == 1) {
            flag2_ = NUM_2;
            return b_;
        } else {
            flag2_ = 0;
            return c_;
        }
    }

private:
    Buffer<bufferType, syncType> a_;
    Buffer<bufferType, syncType> b_;
    Buffer<bufferType, syncType> c_;
    uint32_t flag1_ = 0;
    uint32_t flag1_vec1_ = 0;
    uint32_t flag1_bmm2_ = 0;
    uint32_t flag2_ = 0;
};

// 申请4个buffer + kv复用
template <BufferType bufferType, SyncType syncType = SyncType::INNER_CORE_SYNC>
class BuffersPolicy4buff {
public:
    __aicore__ inline void InitAt(uint32_t offsetBytes, uint32_t slotBytes, TEventID p2cBase = 0, TEventID c2pBase = 0)
    {
        a_.InitTensor(offsetBytes, slotBytes, p2cBase, c2pBase);
        b_.InitTensor(offsetBytes + slotBytes, slotBytes, p2cBase + 1, c2pBase + 1);
        c_.InitTensor(offsetBytes + 2 * slotBytes, slotBytes, p2cBase + 2, c2pBase + 2);
        d_.InitTensor(offsetBytes + 3 * slotBytes, slotBytes, p2cBase + 3, c2pBase + 3);
    }

    __aicore__ inline Buffer<bufferType, syncType>& Get(uint32_t id)
    {
        uint32_t flag = id % 4;
        if (flag == 0) {
            return a_;
        } else if (flag == 1) {
            return b_;
        } else if (flag == 2) { // 2：c_ 缓冲数量
            return c_;
        } else {
            return d_;
        }
    }

    __aicore__ inline Buffer<bufferType, syncType>& Get()
    {
        auto& buffer = Get(head_);
        head_++;
        return buffer;
    }

    // 返回上一次Get的buffer(不推进ring), 与3buff的GetPre语义一致
    __aicore__ inline Buffer<bufferType, syncType>& GetPre()
    {
        return Get(head_ - 1);
    }

    __aicore__ inline Buffer<bufferType, syncType>& GetReused()
    {
        auto& buffer = Get(used_);
        used_ = (used_ - tail_ + 1) % (head_ - tail_) + tail_;
        return buffer;
    }

    __aicore__ inline Buffer<bufferType, syncType>& GetFree()
    {
        if (tail_ == used_) {
            used_++;
        }
        auto& buffer = Get(tail_);
        tail_++;
        return buffer;
    }

private:
    Buffer<bufferType, syncType> a_;
    Buffer<bufferType, syncType> b_;
    Buffer<bufferType, syncType> c_;
    Buffer<bufferType, syncType> d_;
    uint32_t tail_ = 0; // 表示当前正在使用的buffer队列队尾
    uint32_t head_ = 0; // 表示当前正在使用的buffer队列队首+1
    uint32_t used_ = 0; // 表示当前正在使用的buffer，于首尾间，左闭右开
};

} // namespace fia_arch38_matmul
#endif
