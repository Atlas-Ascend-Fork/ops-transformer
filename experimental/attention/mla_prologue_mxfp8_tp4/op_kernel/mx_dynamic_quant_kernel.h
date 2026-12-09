/**
 * MXFP8-E4M3 dynamic activation quantizer (group = 32, scale = UE8M0).
 *
 * Bit-exact rule, established by tests/probe_mx_quant_semantics.py against
 * torch_npu.npu_dynamic_mx_quant on card 7 (128/128 groups matched):
 *
 *     amax  = max(|x|) over the 32-element group
 *     u8    = exponent_field_fp32(amax) - 8          // == floor(log2 amax) + 119
 *     u8    = 0                                       if amax == 0 or the exponent underflows below 8
 *     scale = 2 ** (u8 - 127)                         // bitcast_f32(u8 << 23)
 *     q     = cast_e4m3(saturate(x / scale, +-448))
 *
 * NOTE: this is a *floor* on the exponent.  Do not reuse the rounding of the
 * FP8 tree's PackMxFp8CacheVf, which bumps the exponent when the mantissa is
 * non-zero (round-up); that rule belongs to the KV-cache packing path and
 * disagrees with npu_dynamic_mx_quant here.
 *
 * The emitted scale byte stream is group-major, which is exactly the
 * [.., K/64, 2] pair layout the MX BlockMmad and npu_quant_matmul expect.
 */

#pragma once

#include "kernel_basic_intf.h"
#include "kernel_operator.h"
#include "interface/reg_compute/kernel_reg_compute_intf.h"
#include "interface/reg_compute/kernel_reg_compute_utils.h"

namespace Dsv4Mla950::Mx {

constexpr uint32_t kMxGroup = 32;
constexpr float kFp8E4m3Max = 448.0f;
// exponent_field(amax) - EMAX, with EMAX = 8 for e4m3.
constexpr int16_t kE4m3Emax = 8;

using QuantFp8 = fp8_e4m3fn_t;

static constexpr AscendC::Reg::CastTrait kMxBf16ToFp32 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                                          AscendC::Reg::MaskMergeMode::ZEROING,
                                                          AscendC::RoundMode::UNKNOWN};

static constexpr AscendC::Reg::CastTrait kMxFp32ToFp8 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                         AscendC::Reg::MaskMergeMode::ZEROING,
                                                         AscendC::RoundMode::CAST_RINT};

static constexpr AscendC::Reg::CastTrait kMxU32ToU8 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                       AscendC::Reg::MaskMergeMode::ZEROING,
                                                       AscendC::RoundMode::CAST_NONE};

static constexpr AscendC::Reg::DivSpecificMode kMxDivMode = {AscendC::Reg::MaskMergeMode::ZEROING, false};

/**
 * Quantize `groups` consecutive 32-element groups starting at `input`.
 * `output` receives groups*32 FP8 bytes, `scaleOutput` receives `groups`
 * E8M0 bytes.
 */
__simd_vf__ inline void MxDynamicQuantVf(__ubuf__ QuantFp8* output, __ubuf__ uint8_t* scaleOutput,
                                         __ubuf__ bfloat16_t* input, uint32_t groups)
{
    AscendC::Reg::RegTensor<bfloat16_t> packed;
    AscendC::Reg::RegTensor<float> value;
    AscendC::Reg::RegTensor<float> absValue;
    AscendC::Reg::RegTensor<float> maxValue;
    AscendC::Reg::RegTensor<float> scaleValue;
    AscendC::Reg::RegTensor<float> scaleBroadcast;
    AscendC::Reg::RegTensor<float> normalized;
    AscendC::Reg::RegTensor<float> fp8Min;
    AscendC::Reg::RegTensor<float> fp8Max;
    AscendC::Reg::RegTensor<float> zeroFloat;
    AscendC::Reg::RegTensor<QuantFp8> quantized;
    AscendC::Reg::RegTensor<uint32_t> expField;
    AscendC::Reg::RegTensor<uint32_t> maskFF;
    AscendC::Reg::RegTensor<uint32_t> zeroU32;
    AscendC::Reg::RegTensor<uint32_t> biasU32;
    AscendC::Reg::RegTensor<uint32_t> oneExpU32;
    AscendC::Reg::RegTensor<uint32_t> clamped;
    AscendC::Reg::RegTensor<uint32_t> minExpU32;
    AscendC::Reg::RegTensor<uint32_t> minScaleBits;
    AscendC::Reg::RegTensor<uint32_t> oneScaleBits;
    AscendC::Reg::RegTensor<uint32_t> scaleBits;
    AscendC::Reg::RegTensor<uint32_t> storeExp;
    AscendC::Reg::RegTensor<uint32_t> divExp;
    AscendC::Reg::RegTensor<uint8_t> scaleByte;
    AscendC::Reg::MaskReg isZero;
    AscendC::Reg::MaskReg isLowExp;
    AscendC::Reg::MaskReg isMinScale;

    // UpdateMask takes a non-const reference (it writes back the remaining
    // count), so these must not be const.
    uint32_t groupCount = kMxGroup;
    uint32_t scalarCount = 1;
    auto groupMask = AscendC::Reg::UpdateMask<float>(groupCount);
    auto scalarMask = AscendC::Reg::UpdateMask<float>(scalarCount);

    AscendC::Reg::Duplicate(maskFF, static_cast<uint32_t>(0xFF), scalarMask);
    AscendC::Reg::Duplicate(zeroU32, static_cast<uint32_t>(0), scalarMask);
    AscendC::Reg::Duplicate(biasU32, static_cast<uint32_t>(kE4m3Emax), scalarMask);
    // fp32 exponent field of 1.0f, used as a harmless divisor for zero groups.
    AscendC::Reg::Duplicate(oneExpU32, static_cast<uint32_t>(127), scalarMask);
    // E8M0 has no subnormal encoding.  For non-zero values whose FP32
    // exponent is below the E4M3 bias, clamp the stored exponent to zero
    // instead of allowing unsigned expField - 8 to wrap to 0xff.
    AscendC::Reg::Duplicate(minExpU32, static_cast<uint32_t>(0), scalarMask);
    // E8M0 byte 0 represents 2^-127.  That value is an FP32 subnormal and
    // therefore cannot be formed by the usual exponent-field bitcast
    // (0 << 23 == +0.0f); use its exact FP32 bit pattern for division.
    AscendC::Reg::Duplicate(minScaleBits, static_cast<uint32_t>(0x00400000), scalarMask);
    AscendC::Reg::Duplicate(oneScaleBits, static_cast<uint32_t>(0x3f800000), scalarMask);
    AscendC::Reg::Duplicate(zeroFloat, 0.0f, scalarMask);
    AscendC::Reg::Duplicate(fp8Min, -kFp8E4m3Max, groupMask);
    AscendC::Reg::Duplicate(fp8Max, kFp8E4m3Max, groupMask);

    for (uint32_t group = 0; group < groups; ++group) {
        const uint32_t offset = group * kMxGroup;

        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed, input + offset);
        AscendC::Reg::Cast<float, bfloat16_t, kMxBf16ToFp32>(value, packed, groupMask);
        AscendC::Reg::Abs(absValue, value, groupMask);
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(maxValue, absValue, groupMask);

        // u8 = exponent_field(amax) - 8, or 0 when the whole group is zero.
        AscendC::Reg::ShiftRights(expField, reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(maxValue),
                                  static_cast<int16_t>(23), scalarMask);
        AscendC::Reg::And(expField, expField, maskFF, scalarMask);
        AscendC::Reg::Compare<float, AscendC::CMPMODE::EQ>(isZero, maxValue, zeroFloat, scalarMask);
        AscendC::Reg::Sub(clamped, expField, biasU32, scalarMask);
        AscendC::Reg::Compare<uint32_t, AscendC::CMPMODE::LT>(isLowExp, expField, biasU32, scalarMask);
        AscendC::Reg::Select(clamped, minExpU32, clamped, isLowExp);
        // E8M0 byte 0 is the minimum finite scale (2^-127).  It is also
        // selected for the exact boundary expField==8; bitcasting 0<<23
        // would otherwise produce +0.0f instead of 2^-127.
        AscendC::Reg::Compare<uint32_t, AscendC::CMPMODE::EQ>(isMinScale, clamped, zeroU32, scalarMask);
        // The stored byte and the divisor must be decided separately.
        //   stored : 0 for a zero group, matching npu_dynamic_mx_quant.
        //   divisor: 1.0 for a zero group.  Using the stored 0 would give
        //            bitcast_f32(0 << 23) == 0.0, and 0/0 yields NaN, which
        //            the +-448 clamp cannot repair (it casts to 0x7F).
        AscendC::Reg::Select(storeExp, zeroU32, clamped, isZero);
        AscendC::Reg::Select(divExp, oneExpU32, clamped, isZero);

        // scale = 2 ** (exp - 127)  ==  bitcast_f32(exp << 23)
        AscendC::Reg::ShiftLefts(scaleBits, divExp, static_cast<int16_t>(23), scalarMask);
        AscendC::Reg::Select(scaleBits, minScaleBits, scaleBits, isMinScale);
        AscendC::Reg::Select(scaleBits, oneScaleBits, scaleBits, isZero);
        AscendC::Reg::Duplicate(scaleValue, reinterpret_cast<AscendC::Reg::RegTensor<float>&>(scaleBits), groupMask);

        AscendC::Reg::Duplicate(scaleBroadcast, scaleValue, groupMask);
        AscendC::Reg::Div<float, &kMxDivMode>(normalized, value, scaleBroadcast, groupMask);
        AscendC::Reg::Max(normalized, normalized, fp8Min, groupMask);
        AscendC::Reg::Min(normalized, normalized, fp8Max, groupMask);
        AscendC::Reg::Cast<QuantFp8, float, kMxFp32ToFp8>(quantized, normalized, groupMask);
        AscendC::Reg::StoreAlign<QuantFp8, AscendC::Reg::StoreDist::DIST_PACK4_B32>(output + offset, quantized,
                                                                                    groupMask);

        AscendC::Reg::Cast<uint8_t, uint32_t, kMxU32ToU8>(scaleByte, storeExp, scalarMask);
        AscendC::Reg::Store<uint8_t>(scaleOutput + group, scaleByte, 1);
    }
}

/**
 * MXFP8 quantization from an FP32 source.  This is the second half of the
 * official 717 ``RmsNormDynamicMxQuant`` path: RMSNorm produces FP32 values,
 * then the group-32 MX scale and E4M3 payload are computed without a BF16
 * round-trip in between.
 */
__simd_vf__ inline void MxDynamicQuantFp32Vf(__ubuf__ QuantFp8* output, __ubuf__ uint8_t* scaleOutput,
                                             __ubuf__ float* input, uint32_t groups)
{
    AscendC::Reg::RegTensor<float> value;
    AscendC::Reg::RegTensor<float> absValue;
    AscendC::Reg::RegTensor<float> maxValue;
    AscendC::Reg::RegTensor<float> scaleValue;
    AscendC::Reg::RegTensor<float> scaleBroadcast;
    AscendC::Reg::RegTensor<float> normalized;
    AscendC::Reg::RegTensor<float> fp8Min;
    AscendC::Reg::RegTensor<float> fp8Max;
    AscendC::Reg::RegTensor<float> zeroFloat;
    AscendC::Reg::RegTensor<QuantFp8> quantized;
    AscendC::Reg::RegTensor<uint32_t> expField;
    AscendC::Reg::RegTensor<uint32_t> maskFF;
    AscendC::Reg::RegTensor<uint32_t> zeroU32;
    AscendC::Reg::RegTensor<uint32_t> biasU32;
    AscendC::Reg::RegTensor<uint32_t> oneExpU32;
    AscendC::Reg::RegTensor<uint32_t> clamped;
    AscendC::Reg::RegTensor<uint32_t> minExpU32;
    AscendC::Reg::RegTensor<uint32_t> minScaleBits;
    AscendC::Reg::RegTensor<uint32_t> oneScaleBits;
    AscendC::Reg::RegTensor<uint32_t> scaleBits;
    AscendC::Reg::RegTensor<uint32_t> storeExp;
    AscendC::Reg::RegTensor<uint32_t> divExp;
    AscendC::Reg::RegTensor<uint8_t> scaleByte;
    AscendC::Reg::MaskReg isZero;
    AscendC::Reg::MaskReg isLowExp;
    AscendC::Reg::MaskReg isMinScale;

    uint32_t groupCount = kMxGroup;
    uint32_t scalarCount = 1;
    auto groupMask = AscendC::Reg::UpdateMask<float>(groupCount);
    auto scalarMask = AscendC::Reg::UpdateMask<float>(scalarCount);
    AscendC::Reg::Duplicate(maskFF, static_cast<uint32_t>(0xFF), scalarMask);
    AscendC::Reg::Duplicate(zeroU32, static_cast<uint32_t>(0), scalarMask);
    AscendC::Reg::Duplicate(biasU32, static_cast<uint32_t>(kE4m3Emax), scalarMask);
    AscendC::Reg::Duplicate(oneExpU32, static_cast<uint32_t>(127), scalarMask);
    AscendC::Reg::Duplicate(minExpU32, static_cast<uint32_t>(0), scalarMask);
    AscendC::Reg::Duplicate(minScaleBits, static_cast<uint32_t>(0x00400000), scalarMask);
    AscendC::Reg::Duplicate(oneScaleBits, static_cast<uint32_t>(0x3f800000), scalarMask);
    AscendC::Reg::Duplicate(zeroFloat, 0.0f, scalarMask);
    AscendC::Reg::Duplicate(fp8Min, -kFp8E4m3Max, groupMask);
    AscendC::Reg::Duplicate(fp8Max, kFp8E4m3Max, groupMask);

    for (uint32_t group = 0; group < groups; ++group) {
        const uint32_t offset = group * kMxGroup;
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(value, input + offset);
        AscendC::Reg::Abs(absValue, value, groupMask);
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(maxValue, absValue, groupMask);
        AscendC::Reg::ShiftRights(expField, reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(maxValue),
                                  static_cast<int16_t>(23), scalarMask);
        AscendC::Reg::And(expField, expField, maskFF, scalarMask);
        AscendC::Reg::Compare<float, AscendC::CMPMODE::EQ>(isZero, maxValue, zeroFloat, scalarMask);
        AscendC::Reg::Sub(clamped, expField, biasU32, scalarMask);
        AscendC::Reg::Compare<uint32_t, AscendC::CMPMODE::LT>(isLowExp, expField, biasU32, scalarMask);
        AscendC::Reg::Select(clamped, minExpU32, clamped, isLowExp);
        AscendC::Reg::Compare<uint32_t, AscendC::CMPMODE::EQ>(isMinScale, clamped, zeroU32, scalarMask);
        AscendC::Reg::Select(storeExp, zeroU32, clamped, isZero);
        AscendC::Reg::Select(divExp, oneExpU32, clamped, isZero);
        AscendC::Reg::ShiftLefts(scaleBits, divExp, static_cast<int16_t>(23), scalarMask);
        AscendC::Reg::Select(scaleBits, minScaleBits, scaleBits, isMinScale);
        AscendC::Reg::Select(scaleBits, oneScaleBits, scaleBits, isZero);
        AscendC::Reg::Duplicate(scaleValue, reinterpret_cast<AscendC::Reg::RegTensor<float>&>(scaleBits), groupMask);
        AscendC::Reg::Duplicate(scaleBroadcast, scaleValue, groupMask);
        AscendC::Reg::Div<float, &kMxDivMode>(normalized, value, scaleBroadcast, groupMask);
        AscendC::Reg::Max(normalized, normalized, fp8Min, groupMask);
        AscendC::Reg::Min(normalized, normalized, fp8Max, groupMask);
        AscendC::Reg::Cast<QuantFp8, float, kMxFp32ToFp8>(quantized, normalized, groupMask);
        AscendC::Reg::StoreAlign<QuantFp8, AscendC::Reg::StoreDist::DIST_PACK4_B32>(output + offset, quantized,
                                                                                    groupMask);
        AscendC::Reg::Cast<uint8_t, uint32_t, kMxU32ToU8>(scaleByte, storeExp, scalarMask);
        AscendC::Reg::Store<uint8_t>(scaleOutput + group, scaleByte, 1);
    }
}

/**
 * One AIV per `GroupsPerCore` groups; `Width` elements total.
 * Scale bytes land contiguously in group order.
 */
template <uint32_t Width, uint32_t GroupsPerCore = 4>
__aicore__ inline void RunMxDynamicQuant(GM_ADDR input, GM_ADDR output, GM_ADDR scaleOutput)
{
    static_assert(Width % kMxGroup == 0, "width must be a multiple of 32");
    constexpr uint32_t kGroups = Width / kMxGroup;
    static_assert(kGroups % GroupsPerCore == 0, "groups must split evenly");
    constexpr uint32_t kActiveCores = kGroups / GroupsPerCore;
    constexpr uint32_t kElemsPerCore = GroupsPerCore * kMxGroup;

    constexpr uint32_t kInputUbOffset = 0;
    constexpr uint32_t kOutputUbOffset = 2048;
    constexpr uint32_t kScaleUbOffset = 3072;

    if ASCEND_IS_AIV {
        const uint32_t vectorCore =
            (AscendC::GetBlockIdx() / AscendC::GetTaskRation()) * AscendC::GetTaskRation() + AscendC::GetSubBlockIdx();
        if (vectorCore >= kActiveCores)
            return;

        AscendC::GlobalTensor<bfloat16_t> inputGm;
        AscendC::GlobalTensor<QuantFp8> outputGm;
        AscendC::GlobalTensor<uint8_t> scaleGm;
        inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ QuantFp8*>(output));
        scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(scaleOutput));

        AscendC::LocalTensor<bfloat16_t> inputLocal{AscendC::TPosition::VECIN, kInputUbOffset, kElemsPerCore};
        AscendC::LocalTensor<QuantFp8> outputLocal{AscendC::TPosition::VECOUT, kOutputUbOffset, kElemsPerCore};
        AscendC::LocalTensor<uint8_t> scaleLocal{AscendC::TPosition::VECOUT, kScaleUbOffset, 32};

        AscendC::DataCopy(inputLocal, inputGm[vectorCore * kElemsPerCore], kElemsPerCore);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

        asc_vf_call<MxDynamicQuantVf>(reinterpret_cast<__ubuf__ QuantFp8*>(outputLocal.GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ uint8_t*>(scaleLocal.GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ bfloat16_t*>(inputLocal.GetPhyAddr()), GroupsPerCore);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(outputGm[vectorCore * kElemsPerCore], outputLocal, kElemsPerCore);
        AscendC::DataCopyExtParams scaleCopy{1, GroupsPerCore * static_cast<uint32_t>(sizeof(uint8_t)), 0, 0, 0};
        AscendC::DataCopyPad(scaleGm[vectorCore * GroupsPerCore], scaleLocal, scaleCopy);
        AscendC::PipeBarrier<PIPE_MTE3>();
    }
}

} // namespace Dsv4Mla950::Mx
