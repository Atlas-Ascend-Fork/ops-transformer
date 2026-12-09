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
 * \file vf_mul_sel_softmaxflashv2_cast_nz_dn_mxfp8_v2.h
 * \brief MXFP8场景DN布局softmax VF: FP16 softmax/在线row_sum/无softmaxscale版本
 *
 * 设计要点:
 * 1. 基本块 128*512, m=128 一次处理完整的 128 行 S1, 一行 S1(128 个 FP16=256B)占一个寄存器;
 * 2. 流水为 C1V1C1V1C2V2, 保留 subLoop, 每次 VF 调用处理一个 subloop 的 ubN=256 列;
 * 3. softmax 计算全程 FP16(T=half): S 输入/行 max/exp 均在 FP16 域计算;
 * 4. 在线累积 row_sum: 循环内四路 FP16 累加(每路 ≤ (ubN/4)*p_scale, 不饱和), 循环外两两合并后在
 *    寄存器域展宽为 FP32, 与历史累积和按 max 差因子(= 2 的幂)重缩放合并; 终值按 mloop 对应 slot 以
 *    FP32 存放(softmaxSumBuf_), 供 V2 末块除法与 LSE 使用; 跨 subloop/跨 S2 块不落 FP16;
 * 5. 不乘 softmaxscale(含 Q/K descale): 由 C1 阶段 FIXPIPE 随路完成。
 *
 * 调用侧契约:
 * - m 必须为 128(寄存器一次放下一行 S1), 输入 S 为 FP16, DN 列主序: 第 c 列起始地址为 input + c*m;
 * - softmaxMax/softmaxExp/preLoopMax 状态 tensor 为 FP16, 每个 m=128 个元素;
 * - rowSum 状态 tensor 为 FP32, 每个 m=128 个元素, 与 softmaxMax 同一 slot(mloop%(PRELOAD_N+1));
 *   Update 变体额外读写 preLoopSum/firstLoopSum(FP32), 用于 subloop1 与历史的两级重缩放合并;
 * - P 输出 FP8 按 2-way 打包(2 列 x 128B): 每个 pack 寄存器 = [列A|列B] 各 128B,
 *   由两个 RintZero cast(各列落偶字节)加一条 DeInterleave 拼成, 不使用 Gather 索引表;
 * - P store 的 blockStride/repeatStride 取 (ubN>>2|1, 2), pack 间指针间隔 +32B
 *   (x_exp_k = x_exp + 32*k), m=128 的 L1 排布由调用侧对齐(可通过 VF 接口传值);
 * - pScaleSubLoop0(E8M0) 每行一个, 共 m=128 个值, L1 侧按 s2 分组复制。
 */
#ifndef MUL_SEL_SOFTMAXFLASHV2_CAST_NZ_DN_MXFP8_V2_H_
#define MUL_SEL_SOFTMAXFLASHV2_CAST_NZ_DN_MXFP8_V2_H_
#include "kernel_tensor.h"
#include "vf_basic_block_utils.h"
#include "../../../common/op_kernel/arch35/util_regbase.h"

namespace FaVectorApi {
using AscendC::LocalTensor;
using namespace AscendC;
using namespace Reg;
using namespace regbaseutil;

// half -> uint8(偶/奇): 整数 ps 字节(127+Δk)直接落成 E8M0 字节
static constexpr Reg::CastTrait castTraitU8Zero = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                                   RoundMode::CAST_RINT};
static constexpr Reg::CastTrait castTraitU8One = {Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                                  RoundMode::CAST_RINT};

// half -> float(偶/奇): 宽度展宽后由 Interleave 重组为顺序 fp32[128]
static constexpr Reg::CastTrait castTraitH2FZero = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                    Reg::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
static constexpr Reg::CastTrait castTraitH2FOne = {Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};

// 一条 FP32 向量寄存器承载 64 个元素: 128 行按 lo/hi 两半各 64 行, 高半地址 = 低半地址 + kFp32VregLanes
static constexpr int32_t kFp32VregLanes = 64;

/*
 * NoUpdate: 首个mLoop(isFirstS2Loop), 无历史全局max状态, 仅维护new_global_max。
 * subloop0: 计算本块行max(ln2对齐)后存new_global_max, 以对齐max为基数量化P;
 * subloop1: 与 subloop0 的max合并, 冻结的P0通过pScaleSubLoop0(E8M0)做scale修正。
 */
template <typename T, typename T2, uint16_t ubN = 256, bool NEED_MASK = false>
__simd_vf__ inline void ProcessVec1DnNoUpdateMxfp8V2VF(__ubuf__ T2* x_exp, __ubuf__ T* input_x_local_UB,
                                                       __ubuf__ T* new_global_max, __ubuf__ float* sum_acc,
                                                       __ubuf__ uint8_t* indexesUb, __ubuf__ fp8_e8m0_t* pScaleSubLoop0,
                                                       const uint32_t m, const uint32_t originN, const float pScale,
                                                       const T minValue, const uint32_t blockStride,
                                                       const uint32_t repeatStride, int32_t subLoop, int64_t maskLine)
{
    static_assert(ubN % 8 == 0, "ProcessVec1DnNoUpdateMxfp8V2VF ubN must be multiple of 8");
    RegTensor<T> src0, src1, src2, src3;
    RegTensor<T> local_max;    // running行max: 每次迭代树形归约并入(对齐mainline vmax求法)
    RegTensor<T> max01, max23; // 树形归约中间寄存器: max_01 = max(src0, src1), max_23 = max(src2, src3)
    RegTensor<T> vreg_x_max_b; // subloop1: subloop0 存储的max及exp(旧max-新max)修正因子
    RegTensor<T> vreg_min;
    // 全遮挡行的 max = minValue, 乘 INV_LN2 会溢出(-94439)成 -inf/NaN, 取有限下限
    RegTensor<T> vreg_clamp_floor;
    RegTensor<T> vreg_x_0, vreg_x_1, vreg_x_2, vreg_x_3;
    RegTensor<T> vreg_x_exp_0, vreg_x_exp_1, vreg_x_exp_2, vreg_x_exp_3;
    RegTensor<T> vreg_ln_p_scale; // ln(pScale)广播为整寄存器FP16
    RegTensor<T> vreg_ln_p_scale_lo, vreg_ln_p_scale_hi;
    RegTensor<float> vreg_p_scale_f;
    RegTensor<float> vreg_ln_p_scale_f;
    RegTensor<T2> vreg_x_exp_fp8_0, vreg_x_exp_fp8_1;
    RegTensor<T2> vreg_x_exp_f8_pack_0, vreg_x_exp_f8_pack_1;
    RegTensor<T> vreg_ps_k0, vreg_ps_k1, vreg_ps_dk; // ps 字节整数计算用(k_old, k_new, 127+Δk)
    RegTensor<fp8_e8m0_t> vreg_p_scale_f8e8m0_0, vreg_p_scale_f8e8m0_1;

    MaskReg preg_108 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg preg_134 = CreateMask<uint8_t, MaskPattern::ALL>();
    MaskReg preg_135 = CreateMask<T, MaskPattern::ALL>();
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();

    // row_sum: 循环内四路 fp16 累加(每路 ≤ (ubN/4)*p_scale, 不饱和), 循环外两两合并后以 fp16 写出;
    // 跨 subloop/跨 S2 块的累加由调用侧在 fp32 域完成
    // 四路独立累加器: 打破循环内 4 个 Add 的串行依赖, 循环外再合并
    RegTensor<T> sum_a, sum_b, sum_c, sum_d;

    // 2个pack寄存器store起始指针, pack间+32(T2元素)的间隔约定
    __ubuf__ T2* x_exp_1 = x_exp + 32;

    __ubuf__ T* src_ub0 = input_x_local_UB;
    __ubuf__ T* src_ub1 = src_ub0 + m;
    __ubuf__ T* src_ub2 = src_ub0 + m * 2;
    __ubuf__ T* src_ub3 = src_ub0 + m * 3;

    Duplicate(local_max, minValue);
    Duplicate(vreg_min, minValue);
    Duplicate(vreg_clamp_floor, static_cast<T>(-46000.0f));
    Duplicate(sum_a, (T)0);
    Duplicate(sum_b, (T)0);
    Duplicate(sum_c, (T)0);
    Duplicate(sum_d, (T)0);
    // ln(pScale)在float域计算, 再广播成整寄存器FP16
    Duplicate(vreg_p_scale_f, pScale);
    Ln(vreg_ln_p_scale_f, vreg_p_scale_f, preg_f);
    Cast<T, float, castTraitRintZero>(vreg_ln_p_scale_lo, vreg_ln_p_scale_f, preg_f);
    Cast<T, float, castTraitRintOne>(vreg_ln_p_scale_hi, vreg_ln_p_scale_f, preg_f);
    Or((RegTensor<uint16_t>&)vreg_ln_p_scale, (RegTensor<uint16_t>&)vreg_ln_p_scale_lo,
       (RegTensor<uint16_t>&)vreg_ln_p_scale_hi, preg_108);

    // S2尾部列填充minValue: 不影响行max, 对应P为0(对p*V无贡献)
    for (uint16_t i = originN; i < ubN; ++i) {
        StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)input_x_local_UB + i * m, vreg_min, preg_135);
    }
    mem_bar(VST_VLD);

    // 4 列一组的行max; 需遮挡时前 floor(maskLine/4) 组整组可见, 单独走无遮挡循环,
    // 其余组在 load 后按前缀 mask 写 minValue: 循环内无标量分支, 不打断 VF 流水
    const uint16_t maxLoopNum = static_cast<uint16_t>(ubN / 4);
    uint16_t plainIterEnd = maxLoopNum;
    uint16_t partialIterEnd = maxLoopNum; // [plainIterEnd, partialIterEnd) 为部分遮挡列, 之后是全遮挡列
    if constexpr (NEED_MASK) {
        int64_t mLine = maskLine;
        plainIterEnd = (mLine <= 0) ?
                           static_cast<uint16_t>(0) :
                           ((mLine >= static_cast<int64_t>(ubN)) ? maxLoopNum : static_cast<uint16_t>(mLine >> 2));
        // 全遮挡组起点: 该组 4 列都满足 c - maskLine >= m, 只需把 minValue 写回, 不必 load/mask/select
        int64_t fullIterStart = (mLine + static_cast<int64_t>(m) + 3) >> 2;
        partialIterEnd =
            (fullIterStart <= static_cast<int64_t>(plainIterEnd)) ?
                plainIterEnd :
                ((fullIterStart >= static_cast<int64_t>(maxLoopNum)) ? maxLoopNum :
                                                                       static_cast<uint16_t>(fullIterStart));
    }
    for (uint16_t iter_m = 0; iter_m < plainIterEnd; ++iter_m) {
        LoadAlign(src0, src_ub0 + iter_m * m * 4);
        LoadAlign(src1, src_ub1 + iter_m * m * 4);
        LoadAlign(src2, src_ub2 + iter_m * m * 4);
        LoadAlign(src3, src_ub3 + iter_m * m * 4);
        Max(max01, src0, src1, preg_108);           // max_01 = max(src0, src1)
        Max(max23, src2, src3, preg_108);           // max_23 = max(src2, src3)
        Max(max01, max01, max23, preg_108);         // max_01 = max(max_01, max_23)
        Max(local_max, local_max, max01, preg_108); // running max = max(max_01, running max)
    }
    if constexpr (NEED_MASK) {
        // 本迭代 4 个自然顺序列 c = 4*iter_m + k 的不可见行数 = c - maskLine(夹到 [0, m]),
        // 前缀 mask 命中后 Select 写成 minValue: 与尾部填充列同值, 行 max 与 exp 均不受影响;
        // 遮挡与 load/max 共用一条流水, 不再额外遍历 S
        const int32_t maskLineI32 = static_cast<int32_t>(maskLine);
        const int32_t mLimit = static_cast<int32_t>(m);
        for (uint16_t iter_m = plainIterEnd; iter_m < partialIterEnd; ++iter_m) {
            LoadAlign(src0, src_ub0 + iter_m * m * 4);
            LoadAlign(src1, src_ub1 + iter_m * m * 4);
            LoadAlign(src2, src_ub2 + iter_m * m * 4);
            LoadAlign(src3, src_ub3 + iter_m * m * 4);
            int32_t k0 = static_cast<int32_t>(iter_m) * 4 - maskLineI32;
            int32_t k1 = k0 + 1;
            int32_t k2 = k0 + 2;
            int32_t k3 = k0 + 3;
            uint32_t c0 = k0 <= 0 ? 0U : (k0 >= mLimit ? static_cast<uint32_t>(mLimit) : static_cast<uint32_t>(k0));
            uint32_t c1 = k1 <= 0 ? 0U : (k1 >= mLimit ? static_cast<uint32_t>(mLimit) : static_cast<uint32_t>(k1));
            uint32_t c2 = k2 <= 0 ? 0U : (k2 >= mLimit ? static_cast<uint32_t>(mLimit) : static_cast<uint32_t>(k2));
            uint32_t c3 = k3 >= mLimit ? static_cast<uint32_t>(mLimit) : static_cast<uint32_t>(k3);
            MaskReg preg_mask0 = UpdateMask<uint16_t>(c0);
            MaskReg preg_mask1 = UpdateMask<uint16_t>(c1);
            MaskReg preg_mask2 = UpdateMask<uint16_t>(c2);
            MaskReg preg_mask3 = UpdateMask<uint16_t>(c3);
            Select(src0, vreg_min, src0, preg_mask0);
            Select(src1, vreg_min, src1, preg_mask1);
            Select(src2, vreg_min, src2, preg_mask2);
            Select(src3, vreg_min, src3, preg_mask3);
            // 写回 UB, 供 exp 循环读取已遮挡的 S
            uint32_t colBase = static_cast<uint32_t>(iter_m) * 4U;
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)src_ub0 + colBase * m, src0, preg_135);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)src_ub1 + colBase * m, src1, preg_135);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)src_ub2 + colBase * m, src2, preg_135);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)src_ub3 + colBase * m, src3, preg_135);
            Max(max01, src0, src1, preg_108);
            Max(max23, src2, src3, preg_108);
            Max(max01, max01, max23, preg_108);
            Max(local_max, local_max, max01, preg_108);
        }
        // 全遮挡列: S 直接写 minValue, 省掉 load / UpdateMask / Select
        for (uint16_t iter_m = partialIterEnd; iter_m < maxLoopNum; ++iter_m) {
            uint32_t colBaseFull = static_cast<uint32_t>(iter_m) * 4U;
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)src_ub0 + colBaseFull * m, vreg_min, preg_135);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)src_ub1 + colBaseFull * m, vreg_min, preg_135);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)src_ub2 + colBaseFull * m, vreg_min, preg_135);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)src_ub3 + colBaseFull * m, vreg_min, preg_135);
        }
        mem_bar(VST_VLD); // 遮挡后的 S 已写回 UB, exp 循环按正常 load 读取
    }

    // max 向上对齐到 k*LN2, 使 max 差值恰为 2 的幂
    // S 已由 C1 阶段 FIXPIPE 随路乘 softmaxscale, 此处直接使用
    Muls(local_max, local_max, static_cast<T>(INV_LN2), preg_108);
    Max(local_max, local_max, vreg_clamp_floor, preg_108); // 防溢出: 全遮挡行保持有限值, exp 仍为 0
    Truncate<T, RoundMode::CAST_CEIL>(local_max, local_max, preg_108);
    Muls(local_max, local_max, static_cast<T>(LN2), preg_108);

    if (subLoop == 1) {
        // 与 subloop0 的 max 合并; vreg_x_max_b 留作 subloop0 row_sum 的重缩放因子
        LoadAlign(vreg_x_max_b, new_global_max);
        Max(local_max, local_max, vreg_x_max_b, preg_108);
        // ps 字节 = 127 + Δk: max 是 k*LN2 的整数倍, Δk 为精确整数(≤0)
        Muls(vreg_ps_k0, vreg_x_max_b, static_cast<T>(INV_LN2), preg_108);
        Muls(vreg_ps_k1, local_max, static_cast<T>(INV_LN2), preg_108);
        Sub(vreg_ps_dk, vreg_ps_k0, vreg_ps_k1, preg_108);
        Adds(vreg_ps_dk, vreg_ps_dk, static_cast<T>(127), preg_108);
        // row_sum 重缩放因子 exp(旧max-新max), 半域求值
        FusedExpSub(vreg_x_max_b, vreg_x_max_b, local_max, preg_135);
    }

    StoreAlign<T, Reg::StoreDist::DIST_NORM_B16>((__ubuf__ T*&)new_global_max, local_max, preg_108);
    // exp基值 = 对齐max - ln(pScale), 即P量化时预留pScale倍余量
    Sub(local_max, local_max, vreg_ln_p_scale, preg_108);

    uint16_t loopNum = ubN / 4;

    for (uint16_t i0 = 0; i0 < loopNum; ++i0) {
        // 每次 4 列: 前半列 2*i0, 2*i0+1; 后半列 ubN/2+2*i0, +1
        // pack_k = [前半列 c | 后半列 ubN/2+c], c=2*i0+k
        LoadAlign(vreg_x_0, input_x_local_UB + i0 * m * 2);
        LoadAlign(vreg_x_1, input_x_local_UB + ubN * m / 2 + i0 * m * 2);
        LoadAlign(vreg_x_2, input_x_local_UB + i0 * m * 2 + m);
        LoadAlign(vreg_x_3, input_x_local_UB + ubN * m / 2 + i0 * m * 2 + m);

        // 4 个 load 完成后立即做 4 个 exp, 让向量流水拿到更多独立指令
        FusedExpSub(vreg_x_exp_0, vreg_x_0, local_max, preg_134);
        FusedExpSub(vreg_x_exp_1, vreg_x_1, local_max, preg_134);
        FusedExpSub(vreg_x_exp_2, vreg_x_2, local_max, preg_134);
        FusedExpSub(vreg_x_exp_3, vreg_x_3, local_max, preg_134);

        // pack_0 = [列 2*i0 | 列 ubN/2+2*i0]: Cast -> DeInterleave -> Store -> sum Add
        // cast 落独立 fp8 寄存器(不覆盖 exp_0/1), 使 add 能排在 store 之后填流水
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_135);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_1, vreg_x_exp_1, preg_135);
        DeInterleave<T2, Reg::HighLowPart::LOWEST>(vreg_x_exp_f8_pack_0, vreg_x_exp_fp8_0, vreg_x_exp_fp8_1);
        StoreAlign<T2, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp), vreg_x_exp_f8_pack_0, blockStride, repeatStride, preg_134);
        // row_sum: 四路 fp16 累加(每路 ≤ (ubN/4)×p_scale, ubN=256 时约 28k, 不饱和); 跨 subloop 由调用侧在 fp32 域累加
        Add(sum_a, sum_a, vreg_x_exp_0, preg_135); // 四路独立累加器
        Add(sum_b, sum_b, vreg_x_exp_1, preg_135);

        // pack_1 = [列 2*i0+1 | 列 ubN/2+2*i0+1]: Cast -> DeInterleave -> Store -> sum Add
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_2, preg_135);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_1, vreg_x_exp_3, preg_135);
        DeInterleave<T2, Reg::HighLowPart::LOWEST>(vreg_x_exp_f8_pack_1, vreg_x_exp_fp8_0, vreg_x_exp_fp8_1);
        StoreAlign<T2, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp_1), vreg_x_exp_f8_pack_1, blockStride, repeatStride, preg_134);
        Add(sum_c, sum_c, vreg_x_exp_2, preg_135);
        Add(sum_d, sum_d, vreg_x_exp_3, preg_135);
    }

    Add(sum_a, sum_a, sum_b, preg_135);
    Add(sum_c, sum_c, sum_d, preg_135);

    // 分母在寄存器域合并: 两路两半和(half[128])展宽为顺序 fp32[128],
    // 本 subloop 的和再与历史累加合并(重缩放因子为 2 的幂, 合并精确)
    RegTensor<float> fsum_lo;
    RegTensor<float> fsum_hi;
    RegTensor<float> ftmp_lo;
    RegTensor<float> ftmp_hi;
    RegTensor<float> facc_lo;
    RegTensor<float> facc_hi;
    RegTensor<float> fcorr_lo;
    RegTensor<float> fcorr_hi;
    Cast<float, T, castTraitH2FZero>(fsum_lo, sum_a, preg_135);
    Cast<float, T, castTraitH2FOne>(fsum_hi, sum_a, preg_135);
    Interleave((RegTensor<int32_t>&)fsum_lo, (RegTensor<int32_t>&)fsum_hi, (RegTensor<int32_t>&)fsum_lo,
               (RegTensor<int32_t>&)fsum_hi);
    Cast<float, T, castTraitH2FZero>(ftmp_lo, sum_c, preg_135);
    Cast<float, T, castTraitH2FOne>(ftmp_hi, sum_c, preg_135);
    Interleave((RegTensor<int32_t>&)ftmp_lo, (RegTensor<int32_t>&)ftmp_hi, (RegTensor<int32_t>&)ftmp_lo,
               (RegTensor<int32_t>&)ftmp_hi);
    Add(fsum_lo, fsum_lo, ftmp_lo, preg_f);
    Add(fsum_hi, fsum_hi, ftmp_hi, preg_f);
    if (subLoop == 0) {
        StoreAlign(sum_acc, fsum_lo, preg_f);
        StoreAlign(sum_acc + kFp32VregLanes, fsum_hi, preg_f);
    } else {
        // corr = exp(本块 subloop0 max - 新 max): 历史和在 fp32 域先重缩放再累加
        Cast<float, T, castTraitH2FZero>(fcorr_lo, vreg_x_max_b, preg_135);
        Cast<float, T, castTraitH2FOne>(fcorr_hi, vreg_x_max_b, preg_135);
        Interleave((RegTensor<int32_t>&)fcorr_lo, (RegTensor<int32_t>&)fcorr_hi, (RegTensor<int32_t>&)fcorr_lo,
                   (RegTensor<int32_t>&)fcorr_hi);
        LoadAlign(facc_lo, sum_acc);
        LoadAlign(facc_hi, sum_acc + kFp32VregLanes);
        Mul(facc_lo, facc_lo, fcorr_lo, preg_f);
        Mul(facc_hi, facc_hi, fcorr_hi, preg_f);
        Add(facc_lo, facc_lo, fsum_lo, preg_f);
        Add(facc_hi, facc_hi, fsum_hi, preg_f);
        StoreAlign(sum_acc, facc_lo, preg_f);
        StoreAlign(sum_acc + kFp32VregLanes, facc_hi, preg_f);
    }

    if (subLoop == 1) {
        // P0 的 scale 修正因子: 字节 = 127 + Δk 由整数域直接算出, 每行一个共 m=128 个值,
        // 整数 ps 字节 -> uint8(偶/奇) -> OR 合并
        Cast<uint8_t, T, castTraitU8Zero>((RegTensor<uint8_t>&)vreg_p_scale_f8e8m0_0, vreg_ps_dk, preg_108);
        Cast<uint8_t, T, castTraitU8One>((RegTensor<uint8_t>&)vreg_p_scale_f8e8m0_1, vreg_ps_dk, preg_108);
        Or((RegTensor<uint8_t>&)vreg_p_scale_f8e8m0_0, (RegTensor<uint8_t>&)vreg_p_scale_f8e8m0_0,
           (RegTensor<uint8_t>&)vreg_p_scale_f8e8m0_1, preg_134);
        StoreAlign<fp8_e8m0_t, Reg::StoreDist::DIST_NORM_B8>(((__ubuf__ fp8_e8m0_t*&)pScaleSubLoop0),
                                                             vreg_p_scale_f8e8m0_0, preg_134);
    }
}

template <typename T, typename T2, uint16_t ubN = 256, bool NEED_MASK = false>
__aicore__ inline void ProcessVec1DnNoUpdateMxfp8V2(
    const LocalTensor<T2>& dstTensor, const LocalTensor<T>& maxTensor, const LocalTensor<float>& sumAccTensor,
    const LocalTensor<T>& srcTensor, const LocalTensor<uint8_t>& vselrIndexesBuf, const uint32_t m,
    const uint32_t originN, const float pScale, const T minValue, int32_t subLoop,
    const LocalTensor<fp8_e8m0_t>& pScaleSubLoop0Tensor, int64_t maskLine)
{
    __ubuf__ T2* x_exp = (__ubuf__ T2*)dstTensor.GetPhyAddr();
    __ubuf__ T* input_x_local_UB = (__ubuf__ T*)srcTensor.GetPhyAddr();
    __ubuf__ T* new_global_max = (__ubuf__ T*)maxTensor.GetPhyAddr();
    __ubuf__ float* sum_acc = (__ubuf__ float*)sumAccTensor.GetPhyAddr();
    __ubuf__ fp8_e8m0_t* pScaleSubLoop0Ub = (__ubuf__ fp8_e8m0_t*)pScaleSubLoop0Tensor.GetPhyAddr();
    __ubuf__ uint8_t* indexesUb = (__ubuf__ uint8_t*)vselrIndexesBuf.GetPhyAddr();
    // DN FP8 store: block b 落在 ptr + b*blockStride*32B, 步进 repeatStride*32B
    // 每迭代 2 个 pack 指针(相邻 32B), 步进 64B(repeatStride=2)
    const uint32_t blockStride = ubN >> 1 | 0x1;
    const uint32_t repeatStride = 2;

    ProcessVec1DnNoUpdateMxfp8V2VF<T, T2, ubN, NEED_MASK>(x_exp, input_x_local_UB, new_global_max, sum_acc, indexesUb,
                                                          pScaleSubLoop0Ub, m, originN, pScale, minValue, blockStride,
                                                          repeatStride, subLoop, maskLine);
}

/*
 * Update: 非首个mLoop, 行max需与历史全局max合并, 并维护三类修正状态:
 * - pre_loop_max: subloop0 时保存历史全局max, 供 subloop1 计算O重缩放因子;
 * - expMax: O重缩放因子exp(历史max - 新max), V2阶段重缩放已累积的O; sum 在 V1 同步重缩放;
 * - pScaleSubLoop0(E8M0): 本mLoop冻结P0的scale修正因子exp(subloop0 合并max - 新max),
 *   MM2读P0时随路乘。
 * subloop0: P0以max(本块, 历史)为基数量化; subloop1: P1以max(本块, subloop0, 历史)为基数量化。
 */
template <typename T, typename T2, uint16_t ubN = 256, bool NEED_MASK = false>
__simd_vf__ inline void ProcessVec1DnUpdateMxfp8V2VF(__ubuf__ T2* x_exp, __ubuf__ T* input_x_local_UB,
                                                     __ubuf__ T* exp_max, __ubuf__ T* new_global_max,
                                                     __ubuf__ float* sum_acc, __ubuf__ float* pre_loop_sum,
                                                     __ubuf__ float* first_loop_sum, __ubuf__ uint8_t* indexesUb,
                                                     __ubuf__ fp8_e8m0_t* pScaleSubLoop0, const uint32_t m,
                                                     const uint32_t originN, const float pScale, const T minValue,
                                                     const uint32_t blockStride, const uint32_t repeatStride,
                                                     __ubuf__ T* pre_loop_max, int32_t subLoop, int64_t maskLine)
{
    static_assert(ubN % 8 == 0, "ProcessVec1DnUpdateMxfp8V2VF ubN must be multiple of 8");
    RegTensor<T> src0, src1, src2, src3;
    RegTensor<T> local_max;           // running行max: 每次迭代树形归约并入(对齐mainline vmax求法)
    RegTensor<T> max01, max23;        // 树形归约中间寄存器: max_01 = max(src0, src1), max_23 = max(src2, src3)
    RegTensor<T> vreg_x_max_b;        // 历史max/exp修正因子
    RegTensor<T> vreg_subloop_update; // subloop1: P0的scale修正因子exp(subloop0 合并max - 新max)
    RegTensor<T> vreg_min;
    // 全遮挡行的 max = minValue, 乘 INV_LN2 会溢出(-94439)成 -inf/NaN, 取有限下限
    RegTensor<T> vreg_clamp_floor;
    RegTensor<T> vreg_x_0, vreg_x_1, vreg_x_2, vreg_x_3;
    RegTensor<T> vreg_x_exp_0, vreg_x_exp_1, vreg_x_exp_2, vreg_x_exp_3;
    RegTensor<T> vreg_ln_p_scale; // ln(pScale)广播为整寄存器FP16
    RegTensor<T> vreg_ln_p_scale_lo, vreg_ln_p_scale_hi;
    RegTensor<float> vreg_p_scale_f;
    RegTensor<float> vreg_ln_p_scale_f;
    RegTensor<T2> vreg_x_exp_fp8_0, vreg_x_exp_fp8_1;
    RegTensor<T2> vreg_x_exp_f8_pack_0, vreg_x_exp_f8_pack_1;
    RegTensor<T> vreg_ps_k0, vreg_ps_k1, vreg_ps_dk; // ps 字节整数计算用(k_old, k_new, 127+Δk)
    RegTensor<fp8_e8m0_t> vreg_p_scale_f8e8m0_0;
    RegTensor<fp8_e8m0_t> vreg_p_scale_f8e8m0_1;

    MaskReg preg_108 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg preg_134 = CreateMask<uint8_t, MaskPattern::ALL>();
    MaskReg preg_135 = CreateMask<T, MaskPattern::ALL>();
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();

    // row_sum: 循环内四路 fp16 累加(每路 ≤ (ubN/4)*p_scale, 不饱和), 循环外两两合并后以 fp16 写出;
    // 跨 subloop/跨 S2 块的累加由调用侧在 fp32 域完成
    // 四路独立累加器: 打破循环内 4 个 Add 的串行依赖, 循环外再合并
    RegTensor<T> sum_a, sum_b, sum_c, sum_d;

    // 2个pack寄存器store起始指针, pack间+32(T2元素)的间隔约定
    __ubuf__ T2* x_exp_1 = x_exp + 32;

    __ubuf__ T* src_ub0 = input_x_local_UB;
    __ubuf__ T* src_ub1 = src_ub0 + m;
    __ubuf__ T* src_ub2 = src_ub0 + m * 2;
    __ubuf__ T* src_ub3 = src_ub0 + m * 3;

    Duplicate(local_max, minValue);
    Duplicate(vreg_min, minValue);
    Duplicate(vreg_clamp_floor, static_cast<T>(-46000.0f));
    Duplicate(sum_a, (T)0);
    Duplicate(sum_b, (T)0);
    Duplicate(sum_c, (T)0);
    Duplicate(sum_d, (T)0);
    // ln(pScale)在float域计算, 再广播成整寄存器FP16
    Duplicate(vreg_p_scale_f, pScale);
    Ln(vreg_ln_p_scale_f, vreg_p_scale_f, preg_f);
    Cast<T, float, castTraitRintZero>(vreg_ln_p_scale_lo, vreg_ln_p_scale_f, preg_f);
    Cast<T, float, castTraitRintOne>(vreg_ln_p_scale_hi, vreg_ln_p_scale_f, preg_f);
    Or((RegTensor<uint16_t>&)vreg_ln_p_scale, (RegTensor<uint16_t>&)vreg_ln_p_scale_lo,
       (RegTensor<uint16_t>&)vreg_ln_p_scale_hi, preg_108);

    // S2尾部列填充minValue: 不影响行max, 对应P为0(对p*V无贡献)
    for (uint16_t i = originN; i < ubN; ++i) {
        StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)input_x_local_UB + i * m, vreg_min, preg_135);
    }
    mem_bar(VST_VLD);

    // 4 列一组的行max; 需遮挡时前 floor(maskLine/4) 组整组可见, 单独走无遮挡循环,
    // 其余组在 load 后按前缀 mask 写 minValue: 循环内无标量分支, 不打断 VF 流水
    const uint16_t maxLoopNum = static_cast<uint16_t>(ubN / 4);
    uint16_t plainIterEnd = maxLoopNum;
    uint16_t partialIterEnd = maxLoopNum; // [plainIterEnd, partialIterEnd) 为部分遮挡列, 之后是全遮挡列
    if constexpr (NEED_MASK) {
        int64_t mLine = maskLine;
        plainIterEnd = (mLine <= 0) ?
                           static_cast<uint16_t>(0) :
                           ((mLine >= static_cast<int64_t>(ubN)) ? maxLoopNum : static_cast<uint16_t>(mLine >> 2));
        // 全遮挡组起点: 该组 4 列都满足 c - maskLine >= m, 只需把 minValue 写回, 不必 load/mask/select
        int64_t fullIterStart = (mLine + static_cast<int64_t>(m) + 3) >> 2;
        partialIterEnd =
            (fullIterStart <= static_cast<int64_t>(plainIterEnd)) ?
                plainIterEnd :
                ((fullIterStart >= static_cast<int64_t>(maxLoopNum)) ? maxLoopNum :
                                                                       static_cast<uint16_t>(fullIterStart));
    }
    for (uint16_t iter_m = 0; iter_m < plainIterEnd; ++iter_m) {
        LoadAlign(src0, src_ub0 + iter_m * m * 4);
        LoadAlign(src1, src_ub1 + iter_m * m * 4);
        LoadAlign(src2, src_ub2 + iter_m * m * 4);
        LoadAlign(src3, src_ub3 + iter_m * m * 4);
        Max(max01, src0, src1, preg_108);           // max_01 = max(src0, src1)
        Max(max23, src2, src3, preg_108);           // max_23 = max(src2, src3)
        Max(max01, max01, max23, preg_108);         // max_01 = max(max_01, max_23)
        Max(local_max, local_max, max01, preg_108); // running max = max(max_01, running max)
    }
    if constexpr (NEED_MASK) {
        // 本迭代 4 个自然顺序列 c = 4*iter_m + k 的不可见行数 = c - maskLine(夹到 [0, m]),
        // 前缀 mask 命中后 Select 写成 minValue: 与尾部填充列同值, 行 max 与 exp 均不受影响;
        // 遮挡与 load/max 共用一条流水, 不再额外遍历 S
        const int32_t maskLineI32 = static_cast<int32_t>(maskLine);
        const int32_t mLimit = static_cast<int32_t>(m);
        for (uint16_t iter_m = plainIterEnd; iter_m < partialIterEnd; ++iter_m) {
            LoadAlign(src0, src_ub0 + iter_m * m * 4);
            LoadAlign(src1, src_ub1 + iter_m * m * 4);
            LoadAlign(src2, src_ub2 + iter_m * m * 4);
            LoadAlign(src3, src_ub3 + iter_m * m * 4);
            int32_t k0 = static_cast<int32_t>(iter_m) * 4 - maskLineI32;
            int32_t k1 = k0 + 1;
            int32_t k2 = k0 + 2;
            int32_t k3 = k0 + 3;
            uint32_t c0 = k0 <= 0 ? 0U : (k0 >= mLimit ? static_cast<uint32_t>(mLimit) : static_cast<uint32_t>(k0));
            uint32_t c1 = k1 <= 0 ? 0U : (k1 >= mLimit ? static_cast<uint32_t>(mLimit) : static_cast<uint32_t>(k1));
            uint32_t c2 = k2 <= 0 ? 0U : (k2 >= mLimit ? static_cast<uint32_t>(mLimit) : static_cast<uint32_t>(k2));
            uint32_t c3 = k3 >= mLimit ? static_cast<uint32_t>(mLimit) : static_cast<uint32_t>(k3);
            MaskReg preg_mask0 = UpdateMask<uint16_t>(c0);
            MaskReg preg_mask1 = UpdateMask<uint16_t>(c1);
            MaskReg preg_mask2 = UpdateMask<uint16_t>(c2);
            MaskReg preg_mask3 = UpdateMask<uint16_t>(c3);
            Select(src0, vreg_min, src0, preg_mask0);
            Select(src1, vreg_min, src1, preg_mask1);
            Select(src2, vreg_min, src2, preg_mask2);
            Select(src3, vreg_min, src3, preg_mask3);
            // 写回 UB, 供 exp 循环读取已遮挡的 S
            uint32_t colBase = static_cast<uint32_t>(iter_m) * 4U;
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)src_ub0 + colBase * m, src0, preg_135);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)src_ub1 + colBase * m, src1, preg_135);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)src_ub2 + colBase * m, src2, preg_135);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)src_ub3 + colBase * m, src3, preg_135);
            Max(max01, src0, src1, preg_108);
            Max(max23, src2, src3, preg_108);
            Max(max01, max01, max23, preg_108);
            Max(local_max, local_max, max01, preg_108);
        }
        // 全遮挡列: S 直接写 minValue, 省掉 load / UpdateMask / Select
        for (uint16_t iter_m = partialIterEnd; iter_m < maxLoopNum; ++iter_m) {
            uint32_t colBaseFull = static_cast<uint32_t>(iter_m) * 4U;
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)src_ub0 + colBaseFull * m, vreg_min, preg_135);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)src_ub1 + colBaseFull * m, vreg_min, preg_135);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)src_ub2 + colBaseFull * m, vreg_min, preg_135);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)src_ub3 + colBaseFull * m, vreg_min, preg_135);
        }
        mem_bar(VST_VLD); // 遮挡后的 S 已写回 UB, exp 循环按正常 load 读取
    }

    LoadAlign(vreg_x_max_b, new_global_max); // 历史全局 max(前序 mLoop 累积)
    // max 向上对齐到 k*LN2, 使 max 差值恰为 2 的幂
    // S 已由 C1 阶段 FIXPIPE 随路乘 softmaxscale, 此处直接使用
    Muls(local_max, local_max, static_cast<T>(INV_LN2), preg_108);
    Max(local_max, local_max, vreg_clamp_floor, preg_108); // 防溢出: 全遮挡行保持有限值, exp 仍为 0
    Truncate<T, RoundMode::CAST_CEIL>(local_max, local_max, preg_108);
    Muls(local_max, local_max, static_cast<T>(LN2), preg_108);
    // 与历史 max 合并(两者都对齐到 ln2 倍数)
    Max(local_max, local_max, vreg_x_max_b, preg_108);
    if (subLoop == 0) {
        // 保存历史 max, 供 subloop1 算 O 重缩放因子
        StoreAlign<T, Reg::StoreDist::DIST_NORM_B16>((__ubuf__ T*&)pre_loop_max, vreg_x_max_b, preg_108);
        // exp(历史max - 合并max): O 重缩放因子
        FusedExpSub(vreg_x_max_b, vreg_x_max_b, local_max, preg_135);
    } else {
        // ps 字节 = 127 + Δk: max 是 k*LN2 的整数倍, Δk 为精确整数(≤0)
        Muls(vreg_ps_k0, vreg_x_max_b, static_cast<T>(INV_LN2), preg_108);
        Muls(vreg_ps_k1, local_max, static_cast<T>(INV_LN2), preg_108);
        Sub(vreg_ps_dk, vreg_ps_k0, vreg_ps_k1, preg_108);
        Adds(vreg_ps_dk, vreg_ps_dk, static_cast<T>(127), preg_108);
        // subloop0 row_sum 的重缩放因子 exp(subloop0 max - 新max)
        FusedExpSub(vreg_subloop_update, vreg_x_max_b, local_max, preg_135);
        LoadAlign(vreg_x_max_b, pre_loop_max);
        // exp(历史max - 新max): O 重缩放因子
        FusedExpSub(vreg_x_max_b, vreg_x_max_b, local_max, preg_135);
    }

    StoreAlign<T, Reg::StoreDist::DIST_NORM_B16>((__ubuf__ T*&)new_global_max, local_max, preg_108);
    // exp基值 = 对齐max - ln(pScale), 即P量化时预留pScale倍余量
    Sub(local_max, local_max, vreg_ln_p_scale, preg_108);
    StoreAlign<T, Reg::StoreDist::DIST_NORM_B16>((__ubuf__ T*&)exp_max, vreg_x_max_b, preg_108);

    uint16_t loopNum = ubN / 4;

    for (uint16_t i0 = 0; i0 < loopNum; ++i0) {
        // 每次 4 列: 前半列 2*i0, 2*i0+1; 后半列 ubN/2+2*i0, +1
        // pack_k = [前半列 c | 后半列 ubN/2+c], c=2*i0+k
        LoadAlign(vreg_x_0, input_x_local_UB + i0 * m * 2);
        LoadAlign(vreg_x_1, input_x_local_UB + ubN * m / 2 + i0 * m * 2);
        LoadAlign(vreg_x_2, input_x_local_UB + i0 * m * 2 + m);
        LoadAlign(vreg_x_3, input_x_local_UB + ubN * m / 2 + i0 * m * 2 + m);

        // 4 个 load 完成后立即做 4 个 exp, 让向量流水拿到更多独立指令
        FusedExpSub(vreg_x_exp_0, vreg_x_0, local_max, preg_134);
        FusedExpSub(vreg_x_exp_1, vreg_x_1, local_max, preg_134);
        FusedExpSub(vreg_x_exp_2, vreg_x_2, local_max, preg_134);
        FusedExpSub(vreg_x_exp_3, vreg_x_3, local_max, preg_134);

        // pack_0 = [列 2*i0 | 列 ubN/2+2*i0]: Cast -> DeInterleave -> Store -> sum Add
        // cast 落独立 fp8 寄存器(不覆盖 exp_0/1), 使 add 能排在 store 之后填流水
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_135);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_1, vreg_x_exp_1, preg_135);
        DeInterleave<T2, Reg::HighLowPart::LOWEST>(vreg_x_exp_f8_pack_0, vreg_x_exp_fp8_0, vreg_x_exp_fp8_1);
        StoreAlign<T2, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp), vreg_x_exp_f8_pack_0, blockStride, repeatStride, preg_134);
        // row_sum: 四路 fp16 累加(每路 ≤ (ubN/4)×p_scale, ubN=256 时约 28k, 不饱和); 跨 subloop 由调用侧在 fp32 域累加
        Add(sum_a, sum_a, vreg_x_exp_0, preg_135); // 四路独立累加器
        Add(sum_b, sum_b, vreg_x_exp_1, preg_135);

        // pack_1 = [列 2*i0+1 | 列 ubN/2+2*i0+1]: Cast -> DeInterleave -> Store -> sum Add
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_2, preg_135);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_1, vreg_x_exp_3, preg_135);
        DeInterleave<T2, Reg::HighLowPart::LOWEST>(vreg_x_exp_f8_pack_1, vreg_x_exp_fp8_0, vreg_x_exp_fp8_1);
        StoreAlign<T2, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp_1), vreg_x_exp_f8_pack_1, blockStride, repeatStride, preg_134);
        Add(sum_c, sum_c, vreg_x_exp_2, preg_135);
        Add(sum_d, sum_d, vreg_x_exp_3, preg_135);
    }

    Add(sum_a, sum_a, sum_b, preg_135);
    Add(sum_c, sum_c, sum_d, preg_135);

    // 分母在寄存器域合并: 两路两半和(half[128])展宽为顺序 fp32[128]; corr/corr2 为 2 的幂,
    // 历史累积和在 fp32 域重缩放后与本 subloop 的和相加
    RegTensor<float> fsum_lo;
    RegTensor<float> fsum_hi;
    RegTensor<float> ftmp_lo;
    RegTensor<float> ftmp_hi;
    RegTensor<float> facc_lo;
    RegTensor<float> facc_hi;
    RegTensor<float> fpre_lo;
    RegTensor<float> fpre_hi;
    RegTensor<float> ffirst_lo;
    RegTensor<float> ffirst_hi;
    RegTensor<float> fcorr_lo;
    RegTensor<float> fcorr_hi;
    RegTensor<float> fcorr2_lo;
    RegTensor<float> fcorr2_hi;
    Cast<float, T, castTraitH2FZero>(fsum_lo, sum_a, preg_135);
    Cast<float, T, castTraitH2FOne>(fsum_hi, sum_a, preg_135);
    Interleave((RegTensor<int32_t>&)fsum_lo, (RegTensor<int32_t>&)fsum_hi, (RegTensor<int32_t>&)fsum_lo,
               (RegTensor<int32_t>&)fsum_hi);
    Cast<float, T, castTraitH2FZero>(ftmp_lo, sum_c, preg_135);
    Cast<float, T, castTraitH2FOne>(ftmp_hi, sum_c, preg_135);
    Interleave((RegTensor<int32_t>&)ftmp_lo, (RegTensor<int32_t>&)ftmp_hi, (RegTensor<int32_t>&)ftmp_lo,
               (RegTensor<int32_t>&)ftmp_hi);
    Add(fsum_lo, fsum_lo, ftmp_lo, preg_f);
    Add(fsum_hi, fsum_hi, ftmp_hi, preg_f);
    // corr = exp(历史max - 新max): 历史累积和的重缩放因子
    Cast<float, T, castTraitH2FZero>(fcorr_lo, vreg_x_max_b, preg_135);
    Cast<float, T, castTraitH2FOne>(fcorr_hi, vreg_x_max_b, preg_135);
    Interleave((RegTensor<int32_t>&)fcorr_lo, (RegTensor<int32_t>&)fcorr_hi, (RegTensor<int32_t>&)fcorr_lo,
               (RegTensor<int32_t>&)fcorr_hi);
    if (subLoop == 0) {
        // 本 mLoop 首个 subloop: 保存本块之前的累积和(供下个 subloop 重缩放)与本块和
        LoadAlign(facc_lo, sum_acc);
        LoadAlign(facc_hi, sum_acc + kFp32VregLanes);
        StoreAlign(pre_loop_sum, facc_lo, preg_f);
        StoreAlign(pre_loop_sum + kFp32VregLanes, facc_hi, preg_f);
        StoreAlign(first_loop_sum, fsum_lo, preg_f);
        StoreAlign(first_loop_sum + kFp32VregLanes, fsum_hi, preg_f);
        Mul(facc_lo, facc_lo, fcorr_lo, preg_f);
        Mul(facc_hi, facc_hi, fcorr_hi, preg_f);
        Add(facc_lo, facc_lo, fsum_lo, preg_f);
        Add(facc_hi, facc_hi, fsum_hi, preg_f);
    } else {
        // 第二个 subloop: corr2 作用到本 mLoop 首个 subloop 的和, corr 作用到更早的累积和
        Cast<float, T, castTraitH2FZero>(fcorr2_lo, vreg_subloop_update, preg_135);
        Cast<float, T, castTraitH2FOne>(fcorr2_hi, vreg_subloop_update, preg_135);
        Interleave((RegTensor<int32_t>&)fcorr2_lo, (RegTensor<int32_t>&)fcorr2_hi, (RegTensor<int32_t>&)fcorr2_lo,
                   (RegTensor<int32_t>&)fcorr2_hi);
        LoadAlign(fpre_lo, pre_loop_sum);
        LoadAlign(fpre_hi, pre_loop_sum + kFp32VregLanes);
        LoadAlign(ffirst_lo, first_loop_sum);
        LoadAlign(ffirst_hi, first_loop_sum + kFp32VregLanes);
        Mul(ftmp_lo, ffirst_lo, fcorr2_lo, preg_f);
        Mul(ftmp_hi, ffirst_hi, fcorr2_hi, preg_f);
        Add(facc_lo, fsum_lo, ftmp_lo, preg_f);
        Add(facc_hi, fsum_hi, ftmp_hi, preg_f);
        Mul(ftmp_lo, fpre_lo, fcorr_lo, preg_f);
        Mul(ftmp_hi, fpre_hi, fcorr_hi, preg_f);
        Add(facc_lo, facc_lo, ftmp_lo, preg_f);
        Add(facc_hi, facc_hi, ftmp_hi, preg_f);
    }
    StoreAlign(sum_acc, facc_lo, preg_f);
    StoreAlign(sum_acc + kFp32VregLanes, facc_hi, preg_f);

    if (subLoop == 1) {
        // P0 的 scale 修正因子: 字节 = 127 + Δk 由整数域直接算出, 每行一个共 m=128 个值,
        // 整数 ps 字节 -> uint8(偶/奇) -> OR 合并
        Cast<uint8_t, T, castTraitU8Zero>((RegTensor<uint8_t>&)vreg_p_scale_f8e8m0_0, vreg_ps_dk, preg_108);
        Cast<uint8_t, T, castTraitU8One>((RegTensor<uint8_t>&)vreg_p_scale_f8e8m0_1, vreg_ps_dk, preg_108);
        Or((RegTensor<uint8_t>&)vreg_p_scale_f8e8m0_0, (RegTensor<uint8_t>&)vreg_p_scale_f8e8m0_0,
           (RegTensor<uint8_t>&)vreg_p_scale_f8e8m0_1, preg_134);
        StoreAlign<fp8_e8m0_t, Reg::StoreDist::DIST_NORM_B8>(((__ubuf__ fp8_e8m0_t*&)pScaleSubLoop0),
                                                             vreg_p_scale_f8e8m0_0, preg_134);
    }
}

template <typename T, typename T2, uint16_t ubN = 256, bool NEED_MASK = false>
__aicore__ inline void ProcessVec1DnUpdateMxfp8V2(const LocalTensor<T2>& dstTensor, const LocalTensor<T>& maxTensor,
                                                  const LocalTensor<float>& sumAccTensor,
                                                  const LocalTensor<float>& preLoopSumTensor,
                                                  const LocalTensor<float>& firstLoopSumTensor,
                                                  const LocalTensor<T>& srcTensor, const LocalTensor<T>& expMaxTensor,
                                                  const LocalTensor<uint8_t>& vselrIndexesBuf, const uint32_t m,
                                                  const uint32_t originN, const float pScale, const T minValue,
                                                  const LocalTensor<T>& preLoopMaxTensor, int32_t subLoop,
                                                  const LocalTensor<fp8_e8m0_t>& pScaleSubLoop0Tensor, int64_t maskLine)
{
    __ubuf__ T2* x_exp = (__ubuf__ T2*)dstTensor.GetPhyAddr();
    __ubuf__ T* input_x_local_UB = (__ubuf__ T*)srcTensor.GetPhyAddr();
    __ubuf__ T* exp_max = (__ubuf__ T*)expMaxTensor.GetPhyAddr();
    __ubuf__ T* new_global_max = (__ubuf__ T*)maxTensor.GetPhyAddr();
    __ubuf__ float* sum_acc = (__ubuf__ float*)sumAccTensor.GetPhyAddr();
    __ubuf__ float* pre_loop_sum = (__ubuf__ float*)preLoopSumTensor.GetPhyAddr();
    __ubuf__ float* first_loop_sum = (__ubuf__ float*)firstLoopSumTensor.GetPhyAddr();
    __ubuf__ T* pre_loop_max = (__ubuf__ T*)preLoopMaxTensor.GetPhyAddr();
    __ubuf__ fp8_e8m0_t* pScaleSubLoop0Ub = (__ubuf__ fp8_e8m0_t*)pScaleSubLoop0Tensor.GetPhyAddr();
    __ubuf__ uint8_t* indexesUb = (__ubuf__ uint8_t*)vselrIndexesBuf.GetPhyAddr();
    // DN FP8 store: block b 落在 ptr + b*blockStride*32B, 步进 repeatStride*32B
    // 每迭代 2 个 pack 指针(相邻 32B), 步进 64B(repeatStride=2)
    const uint32_t blockStride = ubN >> 1 | 0x1;
    const uint32_t repeatStride = 2;

    ProcessVec1DnUpdateMxfp8V2VF<T, T2, ubN, NEED_MASK>(
        x_exp, input_x_local_UB, exp_max, new_global_max, sum_acc, pre_loop_sum, first_loop_sum, indexesUb,
        pScaleSubLoop0Ub, m, originN, pScale, minValue, blockStride, repeatStride, pre_loop_max, subLoop, maskLine);
}

/*
 * @ingroup ProcessVec1VfDnMxfp8V2
 * @brief MXFP8场景DN布局softmax VF入口: S(FP16) -> P(FP8) + max状态 + E8M0 scale
 * @param [out] dstTensor, P输出LocalTensor(FP8, L1)
 * @param [out] maxTensor, new_global_max(本 subloop 合并后的ln2对齐行max)
 * @param [out] sumAccTensor, 分母累积和(FP32, 每行 m 个值); 本 subloop 的和在寄存器域展宽后与历史合并
 * @param [out] preLoopSumTensor, 本 mLoop 首个 subloop 之前的累积和(FP32), 仅 Update 使用
 * @param [out] firstLoopSumTensor, 本 mLoop 首个 subloop 的和(FP32), 仅 Update 使用
 * @param [in] srcTensor, 输入S LocalTensor(FP16, DN列主序, 第c列起始地址为 + c*m)
 * @param [out] expMaxTensor, O重缩放因子exp(历史max - 新max), 仅Update使用
 * @param [in] vselrIndexesBuf, 预留参数, 当前未使用
 * @param [out] pScaleSubLoop0Tensor, P0的E8M0 scale修正因子, 仅subLoop==1写入
 * @param [in] m, 输入行数, 必须为128(一行S1恰好占满一个寄存器)
 * @param [in] originN, 输入原始列数, 0 < originN <= ubN
 * @param [in] pScale, P量化的scale余量
 * @param [in] preLoopMaxTensor, 之前 mloop 的 max, 仅 Update 使用
 * @param [in] subLoop, subloop 编号(0/1), 对应C1V1C1V1C2V2中的两次V1
 */
template <typename T, typename T2, bool isUpdate = false, uint16_t ubN = 256, bool NEED_MASK = false>
__aicore__ inline void ProcessVec1VfDnMxfp8V2(
    const LocalTensor<T2>& dstTensor, const LocalTensor<T>& maxTensor, const LocalTensor<float>& sumAccTensor,
    const LocalTensor<float>& preLoopSumTensor, const LocalTensor<float>& firstLoopSumTensor,
    const LocalTensor<T>& srcTensor, const LocalTensor<T>& expMaxTensor, TBuf<>* vselrIndexesBuf,
    const LocalTensor<fp8_e8m0_t>& pScaleSubLoop0Tensor, const uint32_t m, const uint32_t originN, const float pScale,
    const T minValue, const LocalTensor<T>& preLoopMaxTensor, int32_t subLoop, int64_t maskLine = 0)
{
    static_assert(IsSameType<T, half>::value, "ProcessVec1VfDnMxfp8V2, T must be half(FP16 softmax)");
    static_assert(IsSameType<T2, fp8_e4m3fn_t>::value, "ProcessVec1VfDnMxfp8V2, T2 must be fp8_e4m3fn(MXFP8)");
    LocalTensor<uint8_t> indexesTensor;
    indexesTensor = vselrIndexesBuf[static_cast<int>(VselrIndexEnum::DN_INDEX)].template Get<uint8_t>();
    if constexpr (!isUpdate) {
        ProcessVec1DnNoUpdateMxfp8V2<T, T2, ubN, NEED_MASK>(dstTensor, maxTensor, sumAccTensor, srcTensor,
                                                            indexesTensor, m, originN, pScale, minValue, subLoop,
                                                            pScaleSubLoop0Tensor, maskLine);
    } else {
        ProcessVec1DnUpdateMxfp8V2<T, T2, ubN, NEED_MASK>(
            dstTensor, maxTensor, sumAccTensor, preLoopSumTensor, firstLoopSumTensor, srcTensor, expMaxTensor,
            indexesTensor, m, originN, pScale, minValue, preLoopMaxTensor, subLoop, pScaleSubLoop0Tensor, maskLine);
    }
}
} // namespace FaVectorApi

#endif // MUL_SEL_SOFTMAXFLASHV2_CAST_NZ_DN_MXFP8_V2_H_
