/* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0. */
#ifndef QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_CRA_SCALAR_FALLBACK_MESSAGE_H_
#define QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_CRA_SCALAR_FALLBACK_MESSAGE_H_
#include "kernel_operator.h"

// Private direct-invoke MIX 1:2 control channel. Do not combine these SS slots
// with high-level Matmul/KFC registration. No GM workspace or data cache used.
namespace CraScalarFallback {
using namespace AscendC;
constexpr uint32_t ReadyFlag = 14U;
constexpr uint32_t CreditFlag = 12U;
constexpr uint32_t RailBytes = 1024U;
constexpr uint32_t BankBytes = 32U;

__aicore__ inline __ssbuf__ volatile uint32_t* Slot(uint32_t rail, uint32_t bank)
{
    return reinterpret_cast<__ssbuf__ volatile uint32_t*>(GetSsbufBaseAddr()) +
           (rail * RailBytes + bank * BankBytes) / sizeof(uint32_t);
}

// Exactly once per active kernel core pair, not once per query.
__aicore__ inline void CubeInit()
{
    for (uint32_t rail = 0U; rail < 2U; ++rail) {
        CrossCoreSetFlag<4, PIPE_S>(CreditFlag + rail * 16U);
        CrossCoreSetFlag<4, PIPE_S>(CreditFlag + 1U + rail * 16U);
    }
}

// The caller first makes its VF-produced local decision visible to Scalar.
// This SS credit is independent of the original P/PS MTE3 buffer credit.
__aicore__ inline void VectorPublish(uint32_t bank, bool fallback)
{
    CrossCoreWaitFlag<4, PIPE_S>(CreditFlag + bank);
    *Slot(GetSubBlockIdx(), bank) = fallback ? 1U : 0U;
    CrossCoreSetFlag<4, PIPE_S>(ReadyFlag + bank);
}

// Call after issuing independent future QK work. This Scalar wait covers only
// the decision. P/PS/alpha data still require their existing P-ready handoff.
__aicore__ inline bool CubeConsume(uint32_t rail, uint32_t bank)
{
    CrossCoreWaitFlag<4, PIPE_S>(ReadyFlag + bank + rail * 16U);
    const uint32_t value = *Slot(rail, bank);
    CrossCoreSetFlag<4, PIPE_S>(CreditFlag + bank + rail * 16U);
    return value != 0U;
}

// Exactly once after all per-query messages, including when there were zero
// messages; matches the final two seed/ack credits without leaving tokens.
__aicore__ inline void VectorDrain()
{
    CrossCoreWaitFlag<4, PIPE_S>(CreditFlag);
    CrossCoreWaitFlag<4, PIPE_S>(CreditFlag + 1U);
}
} // namespace CraScalarFallback
#endif
