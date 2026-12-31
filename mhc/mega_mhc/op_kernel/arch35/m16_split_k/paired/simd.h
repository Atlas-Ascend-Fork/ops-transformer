/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include "device.h"
#define MHC_MX_VF __simd_callee__ __forceinline__

namespace MegaMhc::Schedule::M16SplitKPaired::simd {
using Fp8 = float8_e4m3_t;
template <class T>
struct Register;
template <>
struct Register<uint8_t> {
    using Type = vector_u8;
};
template <>
struct Register<int16_t> {
    using Type = vector_s16;
};
template <>
struct Register<uint16_t> {
    using Type = vector_u16;
};
template <>
struct Register<int32_t> {
    using Type = vector_s32;
};
template <>
struct Register<uint32_t> {
    using Type = vector_u32;
};
template <>
struct Register<float> {
    using Type = vector_f32;
};
template <>
struct Register<T> {
    using Type = vector_bf16;
};
template <>
struct Register<Fp8> {
    using Type = vector_f8e4m3;
};
template <class T>
using Reg = typename Register<T>::Type;

template <class T>
MHC_MX_VF vector_bool all()
{
    if constexpr (sizeof(T) == 1)
        return pset_b8(PAT_ALL);
    if constexpr (sizeof(T) == 2)
        return pset_b16(PAT_ALL);
    if constexpr (sizeof(T) == 4)
        return pset_b32(PAT_ALL);
}
template <class T, class R>
MHC_MX_VF Reg<T> bit_cast(R src)
{
    return (Reg<T>)src;
}
template <class T>
MHC_MX_VF Reg<T> splat(T scalar)
{
    Reg<T> out;
    vbr(out, scalar);
    return out;
}
template <class T>
MHC_MX_VF Reg<T> iota(T start)
{
    Reg<T> out;
    vci(out, start, INC_ORDER);
    return out;
}

#define MHC_MX_VF_BINARY(Name, Inst) \
    template <class R> \
    MHC_MX_VF R Name(vector_bool p, R x, R y) \
    { \
        R out; \
        Inst(out, x, y, p, MODE_ZEROING); \
        return out; \
    }

MHC_MX_VF_BINARY(sub_z, vsub)
MHC_MX_VF_BINARY(mul_z, vmul)
MHC_MX_VF_BINARY(max_z, vmax)
MHC_MX_VF_BINARY(bit_and_z, vand)
MHC_MX_VF_BINARY(bit_or_z, vor)

#undef MHC_MX_VF_BINARY

#define MHC_MX_VF_SCALAR(Name, Inst) \
    template <class R, class S> \
    MHC_MX_VF R Name(vector_bool p, R x, S y) \
    { \
        R out; \
        Inst(out, x, y, p, MODE_ZEROING); \
        return out; \
    }
MHC_MX_VF_SCALAR(add_scalar_z, vadds)
MHC_MX_VF_SCALAR(shift_left_scalar_z, vshls)
MHC_MX_VF_SCALAR(shift_right_scalar_z, vshrs)
#undef MHC_MX_VF_SCALAR

#define MHC_MX_VF_UNARY(Name, Inst) \
    template <class R> \
    MHC_MX_VF R Name(vector_bool p, R x) \
    { \
        R out; \
        Inst(out, x, p, MODE_ZEROING); \
        return out; \
    }

MHC_MX_VF_UNARY(reduce_block_max_z, vcgmax)
#undef MHC_MX_VF_UNARY

#define MHC_MX_VF_COMPARE(Name, Inst) \
    template <class R, class S> \
    MHC_MX_VF vector_bool Name(vector_bool p, R x, S y) \
    { \
        vector_bool out; \
        Inst(out, x, y, p); \
        return out; \
    }

MHC_MX_VF_COMPARE(lt, vcmps_lt)
MHC_MX_VF_COMPARE(ge, vcmps_ge)
MHC_MX_VF_COMPARE(eq, vcmps_eq)
MHC_MX_VF_COMPARE(ne, vcmps_ne)
#undef MHC_MX_VF_COMPARE

template <class R>
MHC_MX_VF R select(vector_bool p, R yes, R no)
{
    R out;
    vsel(out, yes, no, p);
    return out;
}
MHC_MX_VF vector_u16 mask_z(vector_bool p, vector_u16 x)
{
    return bit_and_z(p, x, x);
}
template <int Part>
MHC_MX_VF auto half_part()
{
    static_assert(Part == 0 || Part == 1);
    if constexpr (Part == 0)
        return PART_EVEN;
    else
        return PART_ODD;
}
template <int Part>
MHC_MX_VF auto byte_part()
{
    static_assert(Part >= 0 && Part < 4);
    if constexpr (Part == 0)
        return PART_P0;
    if constexpr (Part == 1)
        return PART_P1;
    if constexpr (Part == 2)
        return PART_P2;
    if constexpr (Part == 3)
        return PART_P3;
}

template <int Part>
MHC_MX_VF vector_f32 widen(vector_bool p, vector_bf16 x)
{
    vector_f32 out;
    vcvt(out, x, p, half_part<Part>(), MODE_ZEROING);
    return out;
}
template <int Part>
MHC_MX_VF vector_bf16 round_bf16(vector_bool p, vector_f32 x)
{
    vector_bf16 out;
    vcvt(out, x, p, ROUND_R, RS_DISABLE, half_part<Part>(), MODE_ZEROING);
    return out;
}
template <int Part>
MHC_MX_VF vector_f8e4m3 round_fp8(vector_bool p, vector_f32 x)
{
    vector_f8e4m3 out;
    vcvt(out, x, p, ROUND_R, RS_ENABLE, byte_part<Part>(), MODE_ZEROING);
    return out;
}

template <class R>
struct Pair {
    R low, high;
};
template <class R>
MHC_MX_VF Pair<R> unzip(R x, R y)
{
    Pair<R> out;
    vdintlv(out.low, out.high, x, y);
    return out;
}
template <class R, class I>
MHC_MX_VF R permute(R x, I index)
{
    if constexpr (__is_same(R, vector_f32)) {
        vector_u32 out;
        vselr(out, (vector_u32)x, index);
        return (vector_f32)out;
    } else {
        R out;
        vselr(out, x, index);
        return out;
    }
}

template <class T>
MHC_MX_VF Reg<T> load(__ubuf__ T* src)
{
    Reg<T> out;
    vlds(out, src, 0, NORM);
    return out;
}
MHC_MX_VF vector_f32 load_broadcast(__ubuf__ float* src)
{
    vector_f32 out;
    vlds(out, src, 0, BRC_B32);
    return out;
}
MHC_MX_VF Pair<vector_f32> load_deinterleaved(__ubuf__ float* src)
{
    Pair<vector_f32> out;
    vlds(out.low, out.high, src, 0, DINTLV_B32);
    return out;
}
template <class T>
MHC_MX_VF void store(__ubuf__ T* dst, Reg<T> x, vector_bool p)
{
    if constexpr (sizeof(T) == 1)
        vsts(x, dst, 0, NORM_B8, p);
    if constexpr (sizeof(T) == 2)
        vsts(x, dst, 0, NORM_B16, p);
    if constexpr (sizeof(T) == 4)
        vsts(x, dst, 0, NORM_B32, p);
}
} // namespace MegaMhc::Schedule::M16SplitKPaired::simd
